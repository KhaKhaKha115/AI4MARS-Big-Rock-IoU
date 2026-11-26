from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from .data import _normalize, find_navcam_root, load_records, read_mask, file_hash
from .metrics import SegmentationMetrics
from .training import load_trained_model, write_json

@dataclass
class RescueConfig:
    tile_size: int = 512
    overlap: float = 0.25
    max_tiles: int = 4
    entropy_threshold: float = 0.6
    rock_threshold: float = 0.25
    binary_fusion: float = 0.0

    def validate(self):
        if self.tile_size < 32 or not 0 <= self.overlap < 1 or self.max_tiles < 1:
            raise ValueError('Invalid crop size, overlap or crop budget')
        if not all((0 <= x <= 1 for x in (self.entropy_threshold, self.rock_threshold, self.binary_fusion))):
            raise ValueError('Thresholds and fusion strength must be in [0,1]')
        return self

def _positions(length, tile, stride):
    if length <= tile:
        return [0]
    return sorted(set([*range(0, length - tile + 1, stride), length - tile]))

@torch.inference_mode()
def predict_with_rescue(model, image, experiment_config, rescue_config=None, mode='rescue', device=None):
    rescue_config = (rescue_config or RescueConfig()).validate()
    if mode not in {'coarse', 'rescue', 'full_tiles'}:
        raise ValueError('Unknown inference mode')
    model.eval()
    device = torch.device(device or next(model.parameters()).device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    image = image.convert('RGB')
    width, height = image.size

    def probabilities(picture, target_size):
        input_image = picture.resize((experiment_config.image_size, experiment_config.image_size), Image.Resampling.BILINEAR)
        from contextlib import nullcontext
        context = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' and experiment_config.mixed_precision else nullcontext()
        with context:
            output = model(_normalize(input_image)[None].to(device))
        logits = F.interpolate(output['logits'].float(), size=target_size, mode='bilinear', align_corners=False)
        probability = logits.softmax(1)[0]
        if rescue_config.binary_fusion:
            if output['rock_logits'] is None:
                raise ValueError('Binary fusion requires a trained binary head')
            binary = F.interpolate(output['rock_logits'].float(), size=target_size, mode='bilinear', align_corners=False).sigmoid()[0, 0]
            rock = (1 - rescue_config.binary_fusion) * probability[3] + rescue_config.binary_fusion * binary
            other = probability[:3] / probability[:3].sum(0).clamp_min(1e-08)
            probability = torch.cat([other * (1 - rock)[None], rock[None]], 0)
        return probability.cpu()
    coarse = probabilities(image, (height, width))
    accumulated, weights = (coarse.clone(), torch.ones((height, width)))
    candidates, selected = ([], [])
    if mode != 'coarse':
        entropy = -(coarse * coarse.clamp_min(1e-08).log()).sum(0) / np.log(4)
        tile = rescue_config.tile_size
        stride = max(1, int(tile * (1 - rescue_config.overlap)))
        for top in _positions(height, tile, stride):
            for left in _positions(width, tile, stride):
                bottom, right = (min(top + tile, height), min(left + tile, width))
                uncertainty = float(torch.quantile(entropy[top:bottom, left:right], 0.95))
                rock = float(torch.quantile(coarse[3, top:bottom, left:right], 0.99))
                candidates.append({'box': (left, top, right, bottom), 'entropy': uncertainty, 'rock_score': rock, 'selection_score': uncertainty + 2 * rock})
        candidates.sort(key=lambda c: (-c['selection_score'], c['box']))
        if mode == 'full_tiles':
            selected = candidates
        else:
            selected = [c for c in candidates if c['entropy'] >= rescue_config.entropy_threshold or c['rock_score'] >= rescue_config.rock_threshold][:rescue_config.max_tiles]
        for candidate in selected:
            left, top, right, bottom = candidate['box']
            crop = image.crop(candidate['box'])
            probability = probabilities(crop, (bottom - top, right - left))
            vertical = torch.hann_window(bottom - top, periodic=False).clamp_min(0.05)
            horizontal = torch.hann_window(right - left, periodic=False).clamp_min(0.05)
            window = vertical[:, None] * horizontal[None, :]
            accumulated[:, top:bottom, left:right] += probability * window
            weights[top:bottom, left:right] += window
    probability = accumulated / weights[None]
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return (probability.argmax(0), {'mode': mode, 'candidate_tiles': len(candidates), 'selected_tiles': len(selected), 'selected_boxes': [list(c['box']) for c in selected], 'seconds': time.perf_counter() - started})

def evaluate_rescue(run_dir, dataset_root, manifest_dir, rescue_config=None, mode='rescue', split='validation', checkpoint_name='best.pt'):
    folder = Path(run_dir)
    status = json.loads((folder / 'status.json').read_text())
    if status.get('state') != 'completed':
        raise ValueError('Complete baseline training before crop-rescue experiments')
    if split not in {'validation', 'm1', 'm2', 'm3'}:
        raise ValueError('Choose validation or a frozen expert test')
    rescue_config = (rescue_config or RescueConfig()).validate()
    model, config, device = load_trained_model(folder, checkpoint_name)
    root = find_navcam_root(dataset_root)
    records = load_records(manifest_dir, split)
    fingerprints = json.loads((Path(manifest_dir) / 'metadata.json').read_text())['fingerprints']
    if fingerprints != json.loads((folder / 'provenance.json').read_text())['manifest_fingerprints']:
        raise ValueError('Rescue manifests differ from the trained model')
    metric, details, timing = (SegmentationMetrics(), [], [])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with Image.open(root / records[0]['image']) as image:
        predict_with_rescue(model, image, config, rescue_config, mode, device)
    for row in records:
        with Image.open(root / row['image']) as image:
            prediction, elapsed = predict_with_rescue(model, image, config, rescue_config, mode, device)
        target = read_mask(root / row['mask'])
        metric.update(prediction, target)
        single = SegmentationMetrics()
        single.update(prediction, target)
        details.append({'id': row['id'], **single.compute()})
        timing.append({'id': row['id'], **elapsed})
    result = {**metric.compute(), 'per_image': details, 'timing': timing, 'rescue_config': asdict(rescue_config), 'mode': mode, 'split': split, 'images': len(records), 'score_resolution': 'native_mask', 'manifest_fingerprint': fingerprints[split], 'checkpoint': checkpoint_name, 'paper_comparable': False, 'checkpoint_sha256': file_hash(folder / checkpoint_name), 'median_seconds': float(np.median([r['seconds'] for r in timing])), 'p95_seconds': float(np.quantile([r['seconds'] for r in timing], 0.95)), 'mean_selected_tiles': float(np.mean([r['selected_tiles'] for r in timing]))}
    result['peak_gpu_gib'] = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else None
    key = hashlib.sha256(json.dumps(asdict(rescue_config), sort_keys=True).encode()).hexdigest()[:8]
    destination = folder / 'evaluation'
    destination.mkdir(exist_ok=True)
    write_json(destination / f'{split}_{mode}_{Path(checkpoint_name).stem}_{key}.json', result)
    return result
