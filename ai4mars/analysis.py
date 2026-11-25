import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage
import torch
from torch.nn import functional as F
from .data import TerrainDataset, find_navcam_root, load_records, read_mask
from .reporting import color_mask
from .training import load_trained_model, require_completed_baseline, write_json

def rock_component_statistics(prediction, target, boundary_width=2):
    prediction, target = (np.array(prediction), np.array(target))
    valid = target != 255
    rocks = (target == 3) & valid
    labels, count = ndimage.label(rocks)
    distance_to_void = ndimage.distance_transform_edt(np.pad(valid, 1, constant_values=False))[1:-1, 1:-1]
    boundary_valid = valid & (distance_to_void > boundary_width)
    boundary = (ndimage.binary_dilation(rocks, iterations=boundary_width) ^ ndimage.binary_erosion(rocks, iterations=boundary_width)) & boundary_valid
    interior = ndimage.binary_erosion(rocks, iterations=boundary_width) & boundary_valid
    rows = []
    for label in range(1, count + 1):
        region = labels == label
        area = int(region.sum())
        rows.append({'labeled_component': label, 'area_pixels': area, 'area_bin': 'small <256' if area < 256 else 'medium 256..4095' if area < 4096 else 'large >=4096', 'rock_recall': float((prediction[region] == 3).mean()), 'missed_pixels': int((prediction[region] != 3).sum())})
    diagnostic = {'rock_boundary_pixels': int((boundary & rocks).sum()), 'rock_boundary_recalled': int((boundary & rocks & (prediction == 3)).sum()), 'rock_interior_pixels': int(interior.sum()), 'rock_interior_recalled': int((interior & (prediction == 3)).sum()), 'false_rock_on_bedrock': int(((prediction == 3) & (target == 1)).sum()), 'false_rock_on_soil': int(((prediction == 3) & (target == 0)).sum()), 'false_rock_on_sand': int(((prediction == 3) & (target == 2)).sum())}
    return (rows, diagnostic)

@torch.inference_mode()
def analyze_baseline(run_dir, dataset_root, manifest_dir, split='validation', max_examples=6):
    if split != 'validation':
        raise ValueError('Preselection error analysis uses validation only; expert tests remain held out')
    folder, _ = require_completed_baseline(run_dir, manifest_dir)
    model, config, device = load_trained_model(folder)
    root = find_navcam_root(dataset_root)
    records = load_records(manifest_dir, split)
    dataset = TerrainDataset(root, records, config)
    components, summaries, examples = ([], [], [])
    started = time.perf_counter()
    for index, row in enumerate(records):
        sample = dataset[index]
        prediction = model(sample['image'][None].to(device))['logits']
        prediction = F.interpolate(prediction.float(), size=sample['native_target'].shape, mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()
        truth = sample['native_target'].numpy()
        found, summary = rock_component_statistics(prediction, truth)
        components.extend(({'id': row['id'], **component} for component in found))
        summaries.append({'id': row['id'], **summary})
        if len(examples) < max_examples and row['counts'][3] > 0:
            examples.append((row, truth, prediction))
    destination = folder / 'analysis'
    destination.mkdir(exist_ok=True)
    component_frame, summary_frame = (pd.DataFrame(components), pd.DataFrame(summaries))
    component_frame.to_csv(destination / 'validation_rock_components.csv', index=False)
    summary_frame.to_csv(destination / 'validation_error_summary.csv', index=False)
    if len(examples):
        figure, axes = plt.subplots(len(examples), 3, figsize=(13, 3.5 * len(examples)), squeeze=False)
        for axes_row, (row, target, prediction) in zip(axes, examples):
            with Image.open(root / row['image']) as image:
                axes_row[0].imshow(image.convert('RGB'))
            axes_row[1].imshow(color_mask(target))
            shown = prediction.copy()
            shown[target == 255] = 255
            axes_row[2].imshow(color_mask(shown))
            for axis, title in zip(axes_row, (row['id'][:35], 'Ground truth', 'Prediction on scored pixels')):
                axis.set_title(title)
                axis.axis('off')
        figure.tight_layout()
        figure.savefig(destination / 'validation_prediction_examples.png', dpi=140)
    write_json(destination / 'analysis_metadata.json', {'split': split, 'seconds': time.perf_counter() - started, 'component_note': 'Connected labeled regions may be fragmented by sparse annotation; not physical instances.', 'size_bins': [256, 4096], 'boundary_width_native_pixels': 2})
    return (component_frame, summary_frame)

@torch.inference_mode()
def mine_training_hard_negatives(run_dir, dataset_root, manifest_dir, fraction=0.2):
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be between zero and one')
    folder, _ = require_completed_baseline(run_dir, manifest_dir)
    model, config, device = load_trained_model(folder)
    root = find_navcam_root(dataset_root)
    records = load_records(manifest_dir, 'train')
    dataset = TerrainDataset(root, records, config, training=False)
    rows = []
    for index, row in enumerate(records):
        sample = dataset[index]
        logits = model(sample['image'][None].to(device))['logits']
        prediction = F.interpolate(logits.float(), size=sample['native_target'].shape, mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()
        truth = sample['native_target'].numpy()
        negatives = (truth != 255) & (truth != 3)
        false_positives = int(((prediction == 3) & negatives).sum())
        if false_positives:
            rows.append({'id': row['id'], 'false_rock_pixels': false_positives, 'false_rock_fraction': false_positives / max(int(negatives.sum()), 1)})
    rows.sort(key=lambda r: (-r['false_rock_fraction'], r['id']))
    selected = rows[:max(1, int(len(rows) * fraction))] if rows else []
    destination = folder / 'analysis'
    destination.mkdir(exist_ok=True)
    write_json(destination / 'training_hard_negatives.json', {'source_split': 'train', 'fraction': fraction, 'selected_ids': [r['id'] for r in selected], 'ranked_training_errors': rows})
    return (tuple((r['id'] for r in selected)), pd.DataFrame(rows))
