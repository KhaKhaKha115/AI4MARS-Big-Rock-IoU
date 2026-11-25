import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import CLASS_NAMES, PALETTE
from .data import read_mask
from .metrics import SegmentationMetrics

def color_mask(mask):
    indices = np.array(mask, dtype=np.int64)
    indices = np.where(indices == 255, 4, indices)
    return np.array(PALETTE, dtype=np.uint8)[indices]

def show_samples(dataset_root, records, count=3):
    rows = records[:count]
    figure, axes = plt.subplots(len(rows), 2, figsize=(10, 4 * len(rows)), squeeze=False)
    for axes_row, row in zip(axes, rows):
        with Image.open(Path(dataset_root) / row['image']) as image:
            axes_row[0].imshow(image.convert('RGB'))
        axes_row[0].set_title(row['id'][:45])
        axes_row[1].imshow(color_mask(read_mask(Path(dataset_root) / row['mask'])))
        axes_row[1].set_title('Supplied terrain labels; dark pixels are ignored')
        for axis in axes_row:
            axis.axis('off')
    figure.legend(handles=[Patch(color=np.array(color) / 255, label=name) for name, color in zip((*CLASS_NAMES, 'ignore'), PALETTE)], loc='lower center', ncol=5)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return figure

def plot_history(run_dir):
    folder = Path(run_dir)
    frame = pd.DataFrame(json.loads((folder / 'history.json').read_text()))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    frame.plot(x='epoch', y='training_loss', ax=axes[0], title='Training objective')
    frame.plot(x='epoch', y=['miou', 'iou_big_rock'], ax=axes[1], title='Validation at native mask resolution')
    frame.plot(x='epoch', y=[f'iou_{name}' for name in CLASS_NAMES[:3]], ax=axes[2], title='Other terrain classes')
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(folder / 'training_curves.png', dpi=140)
    return (frame, figure)

def metric_table(results):
    columns = ['miou', 'iou_soil', 'iou_bedrock', 'iou_sand', 'iou_big_rock', 'big_rock_precision', 'big_rock_recall', 'images', 'valid_pixels']
    return pd.DataFrame({name: {key: result.get(key) for key in columns} for name, result in results.items()}).T

def show_predictions(run_dir, dataset_root, manifest_dir, count=3):
    import torch
    from torch.nn import functional as F
    from .data import TerrainDataset, find_navcam_root, load_records
    from .training import load_trained_model
    model, config, device = load_trained_model(run_dir)
    root = find_navcam_root(dataset_root)
    records = load_records(manifest_dir, 'validation')
    records = sorted(records, key=lambda row: (row['counts'][3] == 0, row['id']))[:count]
    dataset = TerrainDataset(root, records, config)
    figure, axes = plt.subplots(len(records), 3, figsize=(13, 3.7 * len(records)), squeeze=False)
    with torch.inference_mode():
        for index, (row, axes_row) in enumerate(zip(records, axes)):
            sample = dataset[index]
            output = model(sample['image'][None].to(device))['logits']
            target = sample['native_target'].numpy()
            prediction = F.interpolate(output.float(), size=target.shape, mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()
            prediction[target == 255] = 255
            with Image.open(root / row['image']) as image:
                axes_row[0].imshow(image.convert('RGB'))
            axes_row[1].imshow(color_mask(target))
            axes_row[2].imshow(color_mask(prediction))
            for axis, title in zip(axes_row, (row['id'][:35], 'Ground truth', 'Prediction on scored pixels')):
                axis.set_title(title)
                axis.axis('off')
    figure.tight_layout()
    figure.savefig(Path(run_dir) / 'validation_examples.png', dpi=140)
    return figure

def plot_confusion(result, normalize=True):
    matrix = np.array(result['confusion_matrix'], dtype=np.float64)
    if normalize:
        matrix = np.divide(matrix, matrix.sum(1, keepdims=True), out=np.zeros_like(matrix), where=matrix.sum(1, keepdims=True) != 0)
    figure, axis = plt.subplots(figsize=(6, 5))
    picture = axis.imshow(matrix, cmap='Blues')
    axis.set(xticks=range(4), yticks=range(4), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel='Prediction', ylabel='Ground truth', title='Confusion matrix over annotated pixels')
    for y in range(4):
        for x in range(4):
            axis.text(x, y, f'{matrix[y, x]:.2f}' if normalize else f'{matrix[y, x]:.0f}', ha='center', va='center')
    figure.colorbar(picture, ax=axis)
    figure.tight_layout()
    return figure

def collect_results(output_root='outputs', split='validation', checkpoint='best'):
    rows = []
    for path in sorted(Path(output_root).glob(f'*/evaluation/{split}_{checkpoint}.json')):
        result = json.loads(path.read_text())
        config = json.loads((path.parent.parent / 'config.json').read_text())
        provenance = json.loads((path.parent.parent / 'provenance.json').read_text())
        condition = {k: v for k, v in config.items() if k not in {'run_name', 'seed'}}
        condition = {'config': condition, 'pretraining': provenance['pretraining'], 'source_fingerprints': provenance['source_fingerprints']}
        condition_id = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()[:12]
        rows.append({'run': path.parent.parent.name, 'model': config['model'], 'image_size': config['image_size'], 'method': config.get('method', 'baseline'), 'condition': condition_id, 'seed': config['seed'], 'split': split, 'manifest_fingerprint': result['manifest_fingerprint'], 'score_resolution': result['score_resolution'], 'checkpoint': result['checkpoint'], 'pretraining': provenance['pretraining']['scope'], **{k: v for k, v in result.items() if k.startswith('iou_') or k in {'miou', 'big_rock_precision', 'big_rock_recall'}}})
    frame = pd.DataFrame(rows)
    if len(frame) and frame['manifest_fingerprint'].nunique() != 1:
        raise ValueError('Cannot compare results scored on different manifest inventories')
    return frame

def paired_bootstrap(baseline_result, candidate_result, records, repeats=1000, seed=42):
    for key in ('manifest_fingerprint', 'score_resolution', 'split'):
        if baseline_result.get(key) != candidate_result.get(key):
            raise ValueError(f'Paired results differ in {key}')
    a = {r['id']: np.array(r['confusion_matrix']) for r in baseline_result['per_image']}
    b = {r['id']: np.array(r['confusion_matrix']) for r in candidate_result['per_image']}
    if a.keys() != b.keys() or set(a) != {r['id'] for r in records}:
        raise ValueError('Paired bootstrap requires identical scored image inventories')
    groups = {}
    for row in records:
        groups.setdefault(row['group'], []).append(row['id'])
    if len(groups) < 2:
        raise ValueError('At least two observation groups are required for grouped bootstrap')
    group_a = np.stack([sum((a[i] for i in ids), start=np.zeros((4, 4), dtype=np.int64)) for ids in groups.values()])
    group_b = np.stack([sum((b[i] for i in ids), start=np.zeros((4, 4), dtype=np.int64)) for ids in groups.values()])
    random = np.random.default_rng(seed)
    keys = ['miou', *[f'iou_{name}' for name in CLASS_NAMES]]
    deltas = {key: [] for key in keys}
    for _ in range(repeats):
        indices = random.integers(0, len(groups), size=len(groups))
        first, second = (SegmentationMetrics(), SegmentationMetrics())
        first.confusion, second.confusion = (group_a[indices].sum(0), group_b[indices].sum(0))
        first, second = (first.compute(), second.compute())
        for key in keys:
            if first[key] is not None and second[key] is not None:
                deltas[key].append(second[key] - first[key])
    return pd.DataFrame([{'metric': key, 'lower_95': float(np.quantile(values, 0.025)) if values else None, 'upper_95': float(np.quantile(values, 0.975)) if values else None, 'defined_replicates': len(values), 'requested_replicates': repeats} for key, values in deltas.items()])
