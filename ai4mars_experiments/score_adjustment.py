import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from ai4mars.data import file_hash, find_navcam_root, load_records
from ai4mars.metrics import SegmentationMetrics, compare_with_baseline
from ai4mars.training import load_trained_model, make_loader, write_json
from .common import autocast_context, baseline_info, canonical_hash, experiment_sources

def normalized_offsets(offsets):
    values = np.unique(np.r_[np.asarray(offsets, dtype=np.float64), 0.0])
    if values.ndim != 1 or not len(values) or (not np.isfinite(values).all()):
        raise ValueError('Offsets must be a finite one-dimensional grid.')
    return values

def offset_counts(logits, target, offsets):
    offsets = normalized_offsets(offsets)
    scores = np.asarray(logits, dtype=np.float32)
    target = np.asarray(target)
    if scores.shape != (4, *target.shape):
        raise ValueError('Expected four score planes at the native mask resolution.')
    valid = target != 255
    labels = target[valid].astype(np.int64)
    if not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError('Unexpected target labels.')
    nonrock = scores[:3, valid].argmax(0)
    margin = scores[3, valid] - scores[:3, valid].max(0)
    if not np.isfinite(margin).all():
        raise FloatingPointError('Nonfinite validation scores.')
    crossing = np.searchsorted(offsets, -margin.astype(np.float64), side='right')
    bins = len(offsets) + 1
    keys = (labels * 3 + nonrock) * bins + crossing
    return np.bincount(keys, minlength=4 * 3 * bins).reshape(4, 3, bins)

def confusion_at(counts, offset_index):
    values = np.asarray(counts, dtype=np.int64)
    if values.ndim == 3:
        values = values[None]
    if not 0 <= offset_index < values.shape[-1] - 1:
        raise ValueError('Offset index is outside the cached grid.')
    rock = values[..., :offset_index + 1].sum(-1)
    nonrock = values.sum(-1) - rock
    matrix = np.zeros((len(values), 4, 4), dtype=np.int64)
    matrix[:, :, :3] = nonrock
    matrix[:, :, 3] = rock.sum(-1)
    return matrix

def result_at(counts, index, metadata):
    matrices = confusion_at(counts, index)
    metric = SegmentationMetrics()
    metric.confusion = matrices.sum(0)
    details = []
    for sample_id, matrix in zip(metadata['ids'], matrices):
        single = SegmentationMetrics()
        single.confusion = matrix
        details.append({'id': sample_id, **single.compute()})
    return {**metric.compute(), 'per_image': details, 'images': len(matrices), 'offset': metadata['offsets'][index], 'split': metadata['split'], 'checkpoint': 'best.pt', 'checkpoint_sha256': metadata['identity']['checkpoint_sha256'], 'manifest_fingerprint': metadata['identity']['manifest_fingerprint'], 'score_resolution': 'native_mask', 'paper_comparable': False}

@torch.inference_mode()
def _generate_counts(model, config, device, dataset_root, manifest_dir, split, offsets):
    root = find_navcam_root(dataset_root)
    rows = load_records(manifest_dir, split)
    loader = make_loader(root, rows, config.changed(batch_size=1, workers=0))
    counts, ids = ([], [])
    model.eval()
    for index, batch in enumerate(loader):
        with autocast_context(device, config.mixed_precision):
            output = model(batch['image'].to(device))
        target = batch['native_target'][0]
        logits = F.interpolate(output['logits'].float(), size=target.shape, mode='bilinear', align_corners=False)[0].cpu().numpy()
        counts.append(offset_counts(logits, target.numpy(), offsets))
        ids.append(batch['id'][0])
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f'{split}: {index + 1}/{len(rows)} images', flush=True)
        del output, logits
    return (np.stack(counts), ids)

def score_cache_path(baseline_run, manifest_dir, output_root='outputs', *, offsets=None):
    baseline, _, fingerprints = baseline_info(baseline_run, manifest_dir)
    offsets = normalized_offsets(np.linspace(-2, 2, 41) if offsets is None else offsets)
    identity = {'checkpoint_sha256': file_hash(baseline / 'best.pt'), 'manifest_fingerprint': fingerprints['validation'], 'source_fingerprints': experiment_sources(), 'offsets': offsets.tolist(), 'rule': 'rock_logit_minus_best_nonrock_logit_plus_offset_strictly_positive'}
    folder = Path(output_root) / 'score_adjustment' / f'{baseline.name}_{canonical_hash(identity)[:12]}'
    return folder

def build_score_cache(baseline_run, dataset_root, manifest_dir, output_root='outputs', *, offsets=None, device=None):
    baseline, _, fingerprints = baseline_info(baseline_run, manifest_dir)
    offsets = normalized_offsets(np.linspace(-2, 2, 41) if offsets is None else offsets)
    folder = score_cache_path(baseline, manifest_dir, output_root, offsets=offsets)
    identity = {'checkpoint_sha256': file_hash(baseline / 'best.pt'), 'manifest_fingerprint': fingerprints['validation'], 'source_fingerprints': experiment_sources(), 'offsets': offsets.tolist(), 'rule': 'rock_logit_minus_best_nonrock_logit_plus_offset_strictly_positive'}
    if (folder / 'metadata.json').exists():
        metadata, _ = load_score_cache(folder)
        if metadata['identity'] != identity:
            raise ValueError('Cached score identity differs from this request.')
        print('Using cached validation counts:', folder)
        return folder
    model, config, actual_device = load_trained_model(baseline, device=device)
    counts, ids = _generate_counts(model, config, actual_device, dataset_root, manifest_dir, 'validation', offsets)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / 'counts.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, counts=counts)
    temporary.replace(folder / 'counts.npz')
    write_json(folder / 'metadata.json', {'identity': identity, 'split': 'validation', 'offsets': offsets.tolist(), 'ids': ids, 'baseline_name': baseline.name, 'counts_sha256': file_hash(folder / 'counts.npz'), 'device': str(actual_device), 'cache_note': 'Exact sufficient statistics for this fixed offset grid; no expert tuning.'})
    return folder

def load_score_cache(folder):
    folder = Path(folder)
    metadata = json.loads((folder / 'metadata.json').read_text())
    if metadata['split'] != 'validation':
        raise ValueError('Score selection is restricted to validation.')
    if file_hash(folder / 'counts.npz') != metadata['counts_sha256']:
        raise ValueError('Cached score counts failed their checksum.')
    with np.load(folder / 'counts.npz', allow_pickle=False) as archive:
        counts = archive['counts']
    if counts.shape != (len(metadata['ids']), 4, 3, len(metadata['offsets']) + 1):
        raise ValueError('Cached score dimensions do not match their metadata.')
    return (metadata, counts)

def score_sweep(folder):
    metadata, counts = load_score_cache(folder)
    reference = result_at(counts, metadata['offsets'].index(0.0), metadata)
    rows = []
    aggregate = counts.sum(0, keepdims=True)
    aggregate_metadata = dict(metadata, ids=['aggregate'])
    for index, offset in enumerate(metadata['offsets']):
        result = result_at(aggregate, index, aggregate_metadata)
        comparison = compare_with_baseline(result, reference)
        rows.append({'offset': offset, **{key: value for key, value in result.items() if key.startswith('iou_') or key in {'miou', 'big_rock_precision', 'big_rock_recall'}}, 'preserves_classes_and_improves_rock': comparison['preserves_classes_and_improves_rock'], **{f'delta_{key}': value for key, value in comparison['deltas'].items()}})
    return pd.DataFrame(rows)

def freeze_score_adjustment(folder):
    folder = Path(folder)
    metadata, counts = load_score_cache(folder)
    table = score_sweep(folder)
    eligible = table[table['preserves_classes_and_improves_rock']].copy()
    if len(eligible):
        eligible['absolute_offset'] = eligible['offset'].abs()
        chosen = eligible.sort_values(['iou_big_rock', 'miou', 'absolute_offset'], ascending=[False, False, True]).iloc[0]
        offset, status = (float(chosen['offset']), 'preserving_improvement')
    else:
        offset, status = (0.0, 'no_preserving_improvement')
    selected = {'offset': offset, 'status': status, 'selection_split': 'validation', 'identity': metadata['identity'], 'baseline_name': metadata['baseline_name'], 'validation_result': result_at(counts, metadata['offsets'].index(offset), metadata)}
    path = folder / 'frozen_offset.json'
    if path.exists() and json.loads(path.read_text()) != selected:
        raise FileExistsError('This frozen selection differs; preserve it and use a separate cache.')
    write_json(path, selected)
    return path

def evaluate_frozen_offset(frozen_path, baseline_run, dataset_root, manifest_dir, split, *, device=None):
    if split not in {'m1', 'm2', 'm3'}:
        raise ValueError('Choose an expert split after freezing the validation selection.')
    frozen_path = Path(frozen_path)
    frozen = json.loads(frozen_path.read_text())
    if frozen.get('selection_split') != 'validation':
        raise ValueError('The score adjustment must have been selected on validation.')
    baseline, _, fingerprints = baseline_info(baseline_run, manifest_dir)
    if file_hash(baseline / 'best.pt') != frozen['identity']['checkpoint_sha256']:
        raise ValueError('The frozen checkpoint differs from the selected checkpoint.')
    if fingerprints['validation'] != frozen['identity']['manifest_fingerprint']:
        raise ValueError('The validation manifest changed after score selection.')
    if experiment_sources() != frozen['identity']['source_fingerprints']:
        raise ValueError('The evaluation source changed after score selection.')
    offsets = normalized_offsets([frozen['offset']])
    model, config, actual_device = load_trained_model(baseline, device=device)
    counts, ids = _generate_counts(model, config, actual_device, dataset_root, manifest_dir, split, offsets)
    metadata = {'identity': {'checkpoint_sha256': frozen['identity']['checkpoint_sha256'], 'manifest_fingerprint': fingerprints[split]}, 'ids': ids, 'split': split, 'offsets': offsets.tolist()}
    result = result_at(counts, offsets.tolist().index(frozen['offset']), metadata)
    result.update(selection_split='validation', frozen_selection_sha256=file_hash(frozen_path), unadjusted_result=result_at(counts, offsets.tolist().index(0.0), metadata))
    write_json(frozen_path.parent / f'{split}_frozen_offset.json', result)
    return result
