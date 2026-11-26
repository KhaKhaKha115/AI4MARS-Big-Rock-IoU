from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import warnings
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from . import IGNORE_INDEX

def read_mask(path):
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.ndim == 3:
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError(f'Mask is a color visualization rather than class IDs: {path}')
        mask = mask[..., 0]
    if mask.ndim != 2 or not np.isin(mask, [0, 1, 2, 3, IGNORE_INDEX]).all():
        raise ValueError(f'Unexpected mask values: {path}; expected 0,1,2,3,255')
    return mask.astype(np.uint8)

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def _stem(path):
    return re.sub('(?:_merged|_label|_mask)$', '', Path(path).stem, flags=re.I).lower()

def find_navcam_root(dataset_root):
    root = Path(dataset_root).expanduser().resolve()
    candidates = [root, root / 'msl' / 'ncam', root / 'msl']
    if root.exists():
        for child in root.iterdir():
            if child.is_dir() and child.name.lower().startswith('ai4mars'):
                candidates.extend([child / 'msl' / 'ncam', child / 'msl'])
    for candidate in candidates:
        if (candidate / 'labels' / 'train').is_dir() and (candidate / 'images').is_dir():
            return candidate
    raise FileNotFoundError(f'Cannot find extracted MSL Navcam data beneath {root}. Expected msl/ncam/labels/train (v0.6) or msl/labels/train (legacy). Extract the archive first; do not point at a ZIP or .part file.')

def _observation_group(stem, clock_bin_seconds):
    match = re.search('(?<!\\d)(\\d{9,10})(?!\\d)', stem)
    if match:
        return f'clock_bin_{int(match.group(1)) // clock_bin_seconds}'
    return f'unparsed_{stem}'

def discover_records(dataset_root, clock_bin_seconds=3600, workers=4, progress_path=None):
    root = find_navcam_root(dataset_root)
    image_folder = root / 'images' / 'edr'
    if not image_folder.is_dir():
        raise FileNotFoundError(f'Expected original Navcam EDR images: {image_folder}')
    images = {}
    for path in sorted(image_folder.rglob('*')):
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            key = _stem(path)
            if key in images:
                raise ValueError(f'Ambiguous image stem: {key}')
            images[key] = path
    folders = {'pool': root / 'labels' / 'train'}
    for level in (1, 2, 3):
        matches = sorted((root / 'labels' / 'test').glob(f'*min{level}*'))
        matches = [p for p in matches if p.is_dir()]
        if len(matches) != 1:
            raise ValueError(f'Expected one official min{level} folder, found {matches}')
        folders[f'm{level}'] = matches[0]
    records, decoded_hashes = ([], {})
    missing, empty = ([], [])
    source_counts, source_ignored = ({}, defaultdict(int))
    source_class_counts = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    tasks = []
    for split, folder in folders.items():
        mask_paths = sorted(folder.rglob('*.png'))
        source_counts[split] = len(mask_paths)
        for mask_path in mask_paths:
            key = _stem(mask_path)
            if key not in images:
                missing.append(str(mask_path.relative_to(root)))
                continue
            tasks.append((split, key, mask_path))
    if missing:
        raise ValueError(f'{len(missing)} masks have no matching image; first examples: {missing[:5]}')

    def inspect_pair(task):
        split, key, mask_path = task
        mask = read_mask(mask_path)
        valid = mask != IGNORE_INDEX
        ignored = int(mask.size - valid.sum())
        if not valid.any():
            return (split, None, ignored, str(mask_path.relative_to(root)))
        image_path = images[key]
        cached = decoded_hashes.get(key)
        if cached is None:
            raw = image_path.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                rgb = image.convert('RGB')
                shape = rgb.size
                decoded = hashlib.sha256(str(shape).encode() + rgb.tobytes()).hexdigest()
            cached = (decoded, hashlib.sha256(raw).hexdigest(), len(raw), shape)
            decoded_hashes[key] = cached
        if cached[3] != (mask.shape[1], mask.shape[0]):
            raise ValueError(f'Image/mask size mismatch: {mask_path}')
        counts = np.bincount(mask[valid], minlength=4).tolist()
        row = {'id': key, 'source_split': split, 'image': image_path.relative_to(root).as_posix(), 'mask': mask_path.relative_to(root).as_posix(), 'height': int(mask.shape[0]), 'width': int(mask.shape[1]), 'counts': counts, 'ignored_pixels': ignored, 'image_sha256': cached[0], 'image_file_sha256': cached[1], 'image_bytes': cached[2], 'mask_sha256': file_hash(mask_path), 'group': _observation_group(key, clock_bin_seconds)}
        return (split, row, ignored, None)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for checked, (split, row, ignored, excluded) in enumerate(executor.map(inspect_pair, tasks), 1):
            source_ignored[split] += ignored
            if excluded is not None:
                empty.append(excluded)
            else:
                records.append(row)
                source_class_counts[split] += np.array(row['counts'])
            if checked % 500 == 0 or checked == len(tasks):
                print(f'Audited {checked:,}/{len(tasks):,} image/mask pairs...', flush=True)
                if progress_path is not None:
                    progress = Path(progress_path)
                    progress.parent.mkdir(parents=True, exist_ok=True)
                    temporary = progress.with_name(progress.name + '.tmp')
                    temporary.write_text(json.dumps({'checked_pairs': checked, 'total_pairs': len(tasks), 'usable_pairs': len(records)}), encoding='utf-8')
                    temporary.replace(progress)
    for split in folders:
        if not any((r['source_split'] == split for r in records)):
            raise ValueError(f'No usable labeled examples in {split}')
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    hash_groups = {}
    for row in records:
        if row['source_split'] != 'pool':
            continue
        group = find(row['group'])
        previous = hash_groups.setdefault(row['image_sha256'], group)
        parent[find(group)] = find(previous)
    for row in records:
        if row['source_split'] == 'pool':
            row['group'] = find(row['group'])
    train_hashes = {r['image_sha256'] for r in records if r['source_split'] == 'pool'}
    test_hashes = {r['image_sha256'] for r in records if r['source_split'] != 'pool'}
    if train_hashes & test_hashes:
        raise ValueError('Exact decoded-image overlap between official train and test; resolve before splitting')
    fallback = sum((r['group'].startswith('unparsed_') for r in records if r['source_split'] == 'pool'))
    if fallback:
        warnings.warn(f'{fallback} training filenames lack a parsed clock; inspect grouping before training')
    duplicates = defaultdict(set)
    for row in records:
        duplicates[row['image_sha256']].add(row['id'])
    duplicate_groups = [sorted(ids) for ids in duplicates.values() if len(ids) > 1]
    pool_clocks = {_observation_group(r['id'], clock_bin_seconds) for r in records if r['source_split'] == 'pool'}
    expert_clocks = {_observation_group(r['id'], clock_bin_seconds) for r in records if r['source_split'] != 'pool'}
    return (root, records, {'empty_masks_excluded': empty, 'unparsed_training_groups': fallback, 'source_image_count': len(images), 'source_mask_counts': source_counts, 'ignored_pixels_by_source': dict(source_ignored), 'class_pixels_by_source': {key: value.tolist() for key, value in source_class_counts.items()}, 'exact_duplicate_image_groups': duplicate_groups, 'exact_train_test_image_overlap': 0, 'train_expert_shared_clock_bins': len(pool_clocks & expert_clocks), 'missing_image_pairs': 0, 'clock_bin_seconds': clock_bin_seconds, 'grouping_note': 'Filename spacecraft-clock bins are a leakage-reduction heuristic, not verified sols.'})

def prepare_manifests(dataset_root, output_dir='manifests/msl_navcam_seed42', seed=42, validation_fraction=0.1, workers=4, progress_path=None):
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must be between zero and one')
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Manifests already exist: {destination}; load them or choose a new folder')
    root, rows, audit = discover_records(dataset_root, workers=workers, progress_path=progress_path)
    pool = [r for r in rows if r['source_split'] == 'pool']
    groups = defaultdict(list)
    for row in pool:
        groups[row['group']].append(row)
    if len(groups) < 2:
        raise ValueError('At least two independent training groups are required')
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    validation_groups, count = (set(), 0)
    for key in keys[:-1]:
        validation_groups.add(key)
        count += len(groups[key])
        if count >= validation_fraction * len(pool):
            break
    splits = {'train': [r for r in pool if r['group'] not in validation_groups], 'validation': [r for r in pool if r['group'] in validation_groups], **{f'm{i}': [r for r in rows if r['source_split'] == f'm{i}'] for i in (1, 2, 3)}}
    for name, members in splits.items():
        if not members:
            raise ValueError(f'Empty split: {name}')
        counts = np.array([r['counts'] for r in members]).sum(0)
        if name in {'train', 'validation'} and (counts == 0).any():
            raise ValueError(f'{name} lacks a terrain class; review groups or choose a seed before experiments')
    destination.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    summary = []
    for name, members in splits.items():
        text = ''.join((json.dumps(row, sort_keys=True) + '\n' for row in sorted(members, key=lambda r: r['id'])))
        (destination / f'{name}.jsonl').write_text(text, encoding='utf-8', newline='\n')
        fingerprints[name] = hashlib.sha256(text.encode()).hexdigest()
        counts = np.array([r['counts'] for r in members]).sum(0)
        summary.append({'split': name, 'images': len(members), 'groups': len({r['group'] for r in members}), 'valid_pixels': int(counts.sum()), 'rock_fraction': float(counts[3] / counts.sum()), 'class_pixels': dict(zip(('soil', 'bedrock', 'sand', 'big_rock'), counts.tolist())), 'ignored_pixels': sum((r['ignored_pixels'] for r in members))})
    metadata = {'seed': seed, 'requested_validation_fraction': validation_fraction, 'scope': 'MSL Navcam', 'label_ids': {'soil': 0, 'bedrock': 1, 'sand': 2, 'big_rock': 3, 'ignore': 255}, 'fingerprints': fingerprints, 'summary': summary, 'audit': audit, 'source': 'https://zenodo.org/records/15995036', 'paper_test_images_per_mask': 255, 'paper_inventory_matches': all((audit['source_mask_counts'][f'm{i}'] == 255 for i in (1, 2, 3))), 'paper_inventory_note': 'Raw expert-mask file counts only; this does not establish image identity or metric equivalence.'}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8', newline='\n')
    return (root, metadata)

def load_records(manifest_dir, split):
    folder = Path(manifest_dir)
    path = folder / f'{split}.jsonl'
    text = path.read_text(encoding='utf-8')
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    expected = metadata['fingerprints'][split]
    if hashlib.sha256(text.encode()).hexdigest() != expected:
        raise ValueError(f'Manifest fingerprint changed: {path}')
    return [json.loads(line) for line in text.splitlines() if line.strip()]

def training_class_weights(records, cap=5.0):
    counts = np.array([r['counts'] for r in records], dtype=np.float64).sum(0)
    if (counts == 0).any():
        raise ValueError('Cannot weight a class with no training labels')
    weights = np.sqrt(counts.sum() / counts)
    weights /= weights.min()
    return tuple(np.minimum(weights, cap).tolist())

def _normalize(image):
    array = np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return torch.from_numpy((array - mean) / std)

class TerrainDataset(Dataset):

    def __init__(self, root, records, config, training=False):
        self.root, self.records, self.config, self.training = (Path(root), records, config, training)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row, size = (self.records[index], self.config.image_size)
        with Image.open(self.root / row['image']) as original:
            image = original.convert('RGB')
        native = read_mask(self.root / row['mask'])
        mask = Image.fromarray(native)
        if self.training and self.config.crop_mode == 'native_crop':
            scale = max(1.0, size / image.width, size / image.height)
            if scale > 1:
                shape = (int(np.ceil(image.width * scale)), int(np.ceil(image.height * scale)))
                image, mask = (image.resize(shape, Image.Resampling.BILINEAR), mask.resize(shape, Image.Resampling.NEAREST))
            rocks = None
            for _ in range(8):
                left = random.randint(0, image.width - size)
                top = random.randint(0, image.height - size)
                if random.random() < self.config.rock_crop_probability:
                    if rocks is None:
                        rocks = np.argwhere(np.array(mask) == 3)
                    if len(rocks):
                        y, x = rocks[random.randrange(len(rocks))]
                        left = int(np.clip(x - random.randrange(size), 0, image.width - size))
                        top = int(np.clip(y - random.randrange(size), 0, image.height - size))
                box = (left, top, left + size, top + size)
                crop_mask = mask.crop(box)
                if (np.array(crop_mask) != IGNORE_INDEX).any():
                    image, mask = (image.crop(box), crop_mask)
                    break
            else:
                image, mask = (image.resize((size, size), Image.Resampling.BILINEAR), mask.resize((size, size), Image.Resampling.NEAREST))
        else:
            image, mask = (image.resize((size, size), Image.Resampling.BILINEAR), mask.resize((size, size), Image.Resampling.NEAREST))
        if self.training:
            if random.random() < 0.5:
                image, mask = (ImageOps.mirror(image), ImageOps.mirror(mask))
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
        return {'image': _normalize(image), 'target': torch.from_numpy(np.array(mask, dtype=np.int64)), 'native_target': None if self.training else torch.from_numpy(native.astype(np.int64)), 'id': row['id'], 'index': index}

def collate_terrain(samples):
    return {'image': torch.stack([s['image'] for s in samples]), 'target': torch.stack([s['target'] for s in samples]), 'native_target': [s['native_target'] for s in samples], 'id': [s['id'] for s in samples], 'index': [s['index'] for s in samples]}

def make_sampler(records, config, generator):
    hard_ids = set(config.hard_negative_ids)
    if hard_ids - {r['id'] for r in records}:
        raise ValueError('Hard-negative IDs must belong exclusively to the training split')
    rock_p, hard_p = (config.rock_sample_probability, config.hard_negative_probability)
    if rock_p == hard_p == 0:
        return None
    n = len(records)
    weights = np.full(n, (1 - rock_p - hard_p) / n, dtype=np.float64)
    for probability, selected in ((rock_p, np.array([r['counts'][3] > 0 for r in records])), (hard_p, np.array([r['id'] in hard_ids for r in records]))):
        if probability:
            if not selected.any():
                raise ValueError('Requested sampling pool is empty')
            weights[selected] += probability / selected.sum()
    return WeightedRandomSampler(torch.as_tensor(weights), num_samples=n, replacement=True, generator=generator)
