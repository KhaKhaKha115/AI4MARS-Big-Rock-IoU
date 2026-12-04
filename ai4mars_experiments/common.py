from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import pandas as pd
import torch
from torch.nn import functional as F
from ai4mars.data import file_hash, find_navcam_root, load_records
from ai4mars.metrics import SegmentationMetrics
from ai4mars.training import make_loader, require_completed_baseline

def experiment_sources():
    import ai4mars
    folders = {'ai4mars': Path(ai4mars.__file__).parent, 'ai4mars_experiments': Path(__file__).parent}
    return {f'{package}/{path.name}': hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for package, folder in folders.items() for path in sorted(folder.glob('*.py'))}

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def simple_name(value):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', str(value)):
        raise ValueError('Choose a simple study or run name.')
    return str(value)

def baseline_info(run_dir, manifest_dir):
    folder, config = require_completed_baseline(run_dir, manifest_dir)
    metadata = json.loads((Path(manifest_dir) / 'metadata.json').read_text())
    for split in ('train', 'validation'):
        load_records(manifest_dir, split)
    return (folder.resolve(), config, metadata['fingerprints'])

def baseline_status(baselines, manifest_dir):
    rows = []
    for model, folder in baselines.items():
        row = {'model': model, 'run': Path(folder).name, 'ready': False}
        try:
            _, config, _ = baseline_info(folder, manifest_dir)
            if config.model != model:
                raise ValueError('The baseline architecture does not match its model key.')
            row.update(ready=True, effective_batch=config.batch_size * config.accumulation_steps, learning_rate=config.learning_rate)
        except (OSError, ValueError, KeyError) as error:
            row['status'] = str(error)
        rows.append(row)
    return pd.DataFrame(rows)

def autocast_context(device, enabled):
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' and enabled else nullcontext()

@torch.inference_mode()
def evaluate_native(model, loader, device, config, fingerprints, split='validation'):
    model.eval()
    metric, details = (SegmentationMetrics(), [])
    loss_sum, valid_count = (0.0, 0)
    for batch in loader:
        images = batch['image'].to(device)
        with autocast_context(device, config.mixed_precision):
            output = model(images)
        for index, target in enumerate(batch['native_target']):
            if target is None:
                raise ValueError('Native evaluation requires original-resolution masks.')
            logits = F.interpolate(output['logits'][index:index + 1].float(), size=target.shape, mode='bilinear', align_corners=False)
            labels = target.to(device).long()[None]
            valid = int((labels != 255).sum())
            loss_sum += float(F.cross_entropy(logits, labels, ignore_index=255, reduction='sum'))
            valid_count += valid
            prediction = logits.argmax(1)[0].cpu()
            metric.update(prediction, target)
            single = SegmentationMetrics()
            single.update(prediction, target)
            details.append({'id': batch['id'][index], **single.compute()})
        del output, images
    if not valid_count:
        raise ValueError('The evaluation split has no labeled pixels.')
    return {**metric.compute(), 'common_ce': loss_sum / valid_count, 'per_image': details, 'split': split, 'images': len(details), 'manifest_fingerprint': fingerprints[split], 'score_resolution': 'native_mask', 'paper_comparable': False}

def validation_loader(dataset_root, manifest_dir, config):
    root = find_navcam_root(dataset_root)
    evaluation_config = config.changed(batch_size=1, workers=0)
    return make_loader(root, load_records(manifest_dir, 'validation'), evaluation_config)
