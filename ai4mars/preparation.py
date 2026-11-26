from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile
import zlib
ARCHIVE_NAME = 'ai4mars-dataset-merged-0.6.zip'
ARCHIVE_BYTES = 16232481989
ARCHIVE_MD5 = 'daf80a86021253292e6c425f97baa5c6'
SOURCE_URL = 'https://zenodo.org/records/15995036'

def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)

def verify_archive(archive_path, report_path=None, recheck=False):
    path = Path(archive_path)
    info = path.stat()
    if info.st_size != ARCHIVE_BYTES:
        raise ValueError(f'Archive has {info.st_size:,} bytes; expected {ARCHIVE_BYTES:,}')
    if report_path is not None and Path(report_path).exists() and (not recheck):
        cached = json.loads(Path(report_path).read_text(encoding='utf-8'))
        if cached.get('size_bytes') == info.st_size and cached.get('mtime_ns') == info.st_mtime_ns and (cached.get('md5') == ARCHIVE_MD5) and (cached.get('publisher_md5_matches') is True):
            print('Source archive verification is current.')
            return cached
    md5, sha256 = (hashlib.md5(usedforsecurity=False), hashlib.sha256())
    processed, reported = (0, 0)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            md5.update(block)
            sha256.update(block)
            processed += len(block)
            progress = int(processed * 10 / info.st_size)
            if progress > reported:
                print(f'Archive checksum {progress * 10}%', flush=True)
                reported = progress
    if md5.hexdigest() != ARCHIVE_MD5:
        raise ValueError('Publisher checksum mismatch; archive retained and extraction stopped')
    result = {'filename': path.name, 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns, 'md5': md5.hexdigest(), 'sha256': sha256.hexdigest(), 'publisher_md5_matches': True, 'source': SOURCE_URL, 'verified_at_utc': datetime.now(timezone.utc).isoformat()}
    if report_path is not None:
        _write_json(report_path, result)
    return result

def extract_navcam(archive_path, destination, verification):
    if verification.get('md5') != ARCHIVE_MD5 or not verification.get('publisher_md5_matches'):
        raise ValueError('Verify the source archive before extraction')
    archive_path, destination = (Path(archive_path), Path(destination).resolve())
    stat = archive_path.stat()
    if verification.get('size_bytes') != stat.st_size or verification.get('mtime_ns') != stat.st_mtime_ns:
        raise ValueError('Archive changed after verification')
    completion = destination / 'extraction.json'
    if completion.exists():
        cached = json.loads(completion.read_text(encoding='utf-8'))
        if cached.get('source_sha256') == verification['sha256']:
            print('MSL Navcam extraction is already complete.')
            return cached
        raise ValueError('Extraction destination belongs to another archive')
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = [i for i in archive.infolist() if not i.is_dir() and ('/msl/ncam/' in i.filename or i.filename.endswith(('/info.md', '/changelog.md', '/msl/NOTE.txt', '/label_keys.json')))]
        required = sum((i.file_size for i in members))
        if shutil.disk_usage(destination).free < required + 512 * 1024 * 1024:
            raise ValueError('Insufficient disk space for MSL Navcam extraction')
        for index, member in enumerate(members, 1):
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or '..' in relative.parts or any((':' in part for part in relative.parts)):
                raise ValueError(f'Unsafe archive path: {member.filename}')
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Archive path leaves the extraction directory')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                crc = 0
                with target.open('rb') as existing:
                    for block in iter(lambda: existing.read(1024 * 1024), b''):
                        crc = zlib.crc32(block, crc)
                if target.stat().st_size == member.file_size and crc == member.CRC:
                    continue
                raise ValueError(f'Existing extracted file differs from the source: {target}')
            partial = target.with_name(target.name + '.extracting')
            with archive.open(member) as source, partial.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.rename(target)
            if index % 5000 == 0:
                print(f'Extracted {index:,}/{len(members):,} files', flush=True)
    result = {'source_sha256': verification['sha256'], 'source': SOURCE_URL, 'scope': 'MSL Navcam', 'files': len(members), 'uncompressed_bytes': required, 'zip_crc_checked_during_extraction': True}
    _write_json(completion, result)
    return result

def baseline_protocol():
    from .config import baseline_config
    return {'scope': 'AI4MARS merged v0.6 MSL Navcam', 'split': {'seed': 42, 'validation_fraction_target': 0.1, 'grouping': '3600-second filename spacecraft-clock bins with exact-duplicate groups merged'}, 'labels': {'soil': 0, 'bedrock': 1, 'sand': 2, 'big_rock': 3, 'ignore': 255}, 'training_augmentation': {'application': 'on_the_fly', 'crop_mode': 'resize', 'image_interpolation': 'bilinear', 'mask_interpolation': 'nearest', 'horizontal_flip_probability': 0.5, 'brightness_factor_uniform': [0.9, 1.1], 'contrast_factor_uniform': [0.9, 1.1], 'brightness_contrast_independent': True, 'geometric_image_mask_synchronization': True, 'rock_sampling_probability': 0.0, 'hard_negative_probability': 0.0, 'binary_head': False, 'synthetic_images': False}, 'normalization': {'grayscale': 'replicate_to_rgb', 'scale': '0_to_1', 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}, 'evaluation': {'random_augmentation': False, 'resolution': 'native_mask', 'confusion_matrix': 'dataset_wide', 'ignore_target': 255, 'checkpoint_selection': 'highest_validation_miou', 'expert_tests': ['m1', 'm2', 'm3']}, 'default_input_size': 512, 'separate_resolution_ablation': 256, 'baseline_configs': {name: baseline_config(name).to_dict() for name in ('deeplabv3plus', 'segformer', 'mask2former')}, 'selection_guardrail': 'Improve big-rock IoU; do not decrease mIoU, soil, bedrock, or sand IoU.', 'paper_reference': {'m1_gan_big_rock_iou': 0.13, 'comparison': 'external_reference_until_data_and_evaluation_equivalence_are_verified'}}

def save_protocol(path):
    protocol = json.loads(json.dumps(baseline_protocol()))
    if Path(path).exists():
        if json.loads(Path(path).read_text(encoding='utf-8')) != protocol:
            raise ValueError('The saved baseline protocol differs; review changes and version it explicitly')
        return protocol
    _write_json(path, protocol)
    return protocol

def verify_prepared_files(dataset_root, manifest_dir, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    from .data import find_navcam_root, load_records, file_hash
    root = find_navcam_root(dataset_root)
    expected = {}
    for split in ('train', 'validation', 'm1', 'm2', 'm3'):
        for row in load_records(manifest_dir, split):
            for key, digest_key in (('image', 'image_file_sha256'), ('mask', 'mask_sha256')):
                digest = row.get(digest_key)
                if digest is None:
                    raise ValueError('Frozen manifests need raw file hashes; do not regenerate an existing protocol silently')
                if row[key] in expected and expected[row[key]] != digest:
                    raise ValueError(f'Inconsistent frozen hashes: {row[key]}')
                expected[row[key]] = digest

    def inspect(item):
        path, digest = item
        full = root / path
        if file_hash(full) != digest:
            raise ValueError(f'Prepared data changed: {path}')
        return full.stat().st_size
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for number, size in enumerate(executor.map(inspect, sorted(expected.items())), 1):
            total += size
            if number % 5000 == 0:
                print(f'Verified {number:,}/{len(expected):,} frozen files', flush=True)
    return {'verified_files': len(expected), 'verified_bytes': total, 'sha256_matches': True}

def render_label_review(dataset_root, manifest_dir, output_dir, sample_count=24, seed=42):
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    from .data import find_navcam_root, load_records, read_mask
    from .reporting import color_mask
    root = find_navcam_root(dataset_root)
    records = load_records(manifest_dir, 'train')
    random = np.random.default_rng(seed)
    rock = [r for r in records if r['counts'][3] > 0]
    nonrock = [r for r in records if r['counts'][3] == 0]
    ranked = sorted(rock, key=lambda r: (-r['counts'][3] / sum(r['counts']), r['id']))
    selected = ranked[:sample_count // 3]
    remaining = [r for r in rock if r not in selected]
    if remaining:
        selected.extend((remaining[int(i)] for i in random.choice(len(remaining), min(sample_count // 3, len(remaining)), replace=False)))
    if nonrock:
        selected.extend((nonrock[int(i)] for i in random.choice(len(nonrock), min(sample_count - len(selected), len(nonrock)), replace=False)))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for page, start in enumerate(range(0, len(selected), 6), 1):
        figure, axes = plt.subplots(3, 6, figsize=(18, 9), squeeze=False)
        for axis in axes.flat:
            axis.axis('off')
        for offset, row in enumerate(selected[start:start + 6]):
            y, x = (offset // 2, offset % 2 * 3)
            with Image.open(root / row['image']) as image:
                original = np.array(image.convert('RGB'))
            target = read_mask(root / row['mask'])
            colors = color_mask(target)
            overlay = original.copy()
            valid = target != 255
            overlay[valid] = (0.55 * original[valid] + 0.45 * colors[valid]).astype(np.uint8)
            axes[y, x].imshow(original)
            axes[y, x].set_title(row['id'][:29], fontsize=8)
            axes[y, x + 1].imshow(overlay)
            axes[y, x + 1].set_title('Labeled overlay', fontsize=9)
            axes[y, x + 2].imshow(colors, interpolation='nearest')
            axes[y, x + 2].set_title(f'Rock {row['counts'][3] / sum(row['counts']):.1%}; dark=ignore', fontsize=9)
        figure.tight_layout()
        path = output_dir / f'label_review_{page:02d}.png'
        figure.savefig(path, dpi=120)
        plt.close(figure)
        pages.append(path)
    _write_json(Path(manifest_dir) / 'visual_review_samples.json', {'split': 'train', 'seed': seed, 'selection': 'high rock coverage, random rock examples, and random non-rock examples', 'samples': [{'id': row['id'], 'class_pixels': row['counts']} for row in selected]})
    return pages

def create_transfer_package(dataset_root, manifest_dir, output_path, verification, protocol_path):
    from .data import find_navcam_root, load_records
    root = find_navcam_root(dataset_root)
    manifest_dir, output_path = (Path(manifest_dir), Path(output_path))
    if output_path.exists():
        raise FileExistsError(f'Transfer package already exists: {output_path}')
    rows = [row for split in ('train', 'validation', 'm1', 'm2', 'm3') for row in load_records(manifest_dir, split)]
    paths = sorted({row[key] for row in rows for key in ('image', 'mask')})
    entries = [(root / path, 'data/raw/msl/ncam/' + path) for path in paths]
    entries += [(p, 'manifests/' + manifest_dir.name + '/' + p.name) for p in sorted(manifest_dir.iterdir()) if p.is_file()]
    entries.append((Path(protocol_path), 'baseline_protocol.json'))
    total_bytes = sum((path.stat().st_size for path, _ in entries))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_path.parent).free < total_bytes + 128 * 1024 * 1024:
        raise ValueError('Insufficient free space for transfer package')
    temporary = output_path.with_name(output_path.name + '.part')
    if temporary.exists():
        raise FileExistsError(f'Incomplete package already exists: {temporary}')
    index = []
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as package:
        for number, (source_path, archive_name) in enumerate(entries, 1):
            digest = hashlib.sha256()
            with source_path.open('rb') as source, package.open(archive_name, 'w', force_zip64=True) as target:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    digest.update(block)
                    target.write(block)
            index.append({'path': archive_name, 'bytes': source_path.stat().st_size, 'sha256': digest.hexdigest()})
            if number % 2000 == 0:
                print(f'Packaged {number:,}/{len(entries):,} files', flush=True)
        package.writestr('transfer_files.json', json.dumps(index, indent=2) + '\n')
        package.writestr('source_verification.json', json.dumps(verification, indent=2) + '\n')
        package.writestr('TRANSFER_README.txt', 'AI4MARS merged v0.6, MSL Navcam baseline data.\nSource: ' + SOURCE_URL + '\nExtract this ZIP into the public repository root containing ai4mars/ and notebooks/.\nUse the included frozen manifests; do not regenerate the splits.\nImages and labels are originals; training augmentation is applied on the fly.\nRun notebook 00 to check your CUDA Conda kernel, then open notebook 01 to inspect the prepared audit.\nKeep data/ and this archive out of Git. Cite the AI4MARS dataset paper.\n')
    temporary.rename(output_path)
    digest = hashlib.sha256()
    with output_path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(block)
    checksum = digest.hexdigest()
    output_path.with_suffix(output_path.suffix + '.sha256').write_text(checksum + '  ' + output_path.name + '\n', encoding='utf-8', newline='\n')
    result = {'filename': output_path.name, 'size_bytes': output_path.stat().st_size, 'sha256': checksum, 'referenced_data_files': len(paths), 'images': sum((path.startswith('images/') for path in paths)), 'labels': sum((path.startswith('labels/') for path in paths)), 'source_archive_sha256': verification['sha256'], 'manifest_fingerprints': json.loads((manifest_dir / 'metadata.json').read_text())['fingerprints'], 'protocol_sha256': hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()}
    _write_json(output_path.with_suffix(output_path.suffix + '.json'), result)
    return result
