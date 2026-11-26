from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .config import ExperimentConfig
from .data import TerrainDataset, collate_terrain, file_hash, find_navcam_root, load_records, make_sampler
from .losses import ValidMaskSetLoss, binary_rock_loss, dense_loss
from .metrics import SegmentationMetrics, compare_with_baseline
from .models import build_model, freeze_batch_norm

def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)

def environment_report():
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'numpy', 'pandas', 'matplotlib', 'scipy', 'Pillow', 'ipykernel'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': sys.version, 'platform': platform.platform(), 'packages': packages, 'cuda_available': torch.cuda.is_available(), 'torch_cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if torch.cuda.is_available() else None, 'determinism': 'Seeded workers and generators; deterministic algorithms warn on unsupported operations. Different GPU/software stacks may differ.'}

def source_fingerprints():
    return {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob('*.py'))}

def _rng_state(generator):
    state = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], 'numpy': {'name': state[0], 'keys': torch.from_numpy(state[1].astype(np.int64)), 'position': state[2], 'gaussian': state[3], 'cached': state[4]}, 'loader': generator.get_state()}

def _restore_rng(state, generator):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].cpu().numpy().astype(np.uint32), n['position'], n['gaussian'], n['cached']))
    generator.set_state(state['loader'].cpu())

def make_loader(root, records, config, training=False, generator=None):
    dataset = TerrainDataset(root, records, config, training)
    sampler = make_sampler(records, config, generator) if training else None
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=training and sampler is None, sampler=sampler, num_workers=config.workers, collate_fn=collate_terrain, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=generator)

def _loss(output, target, config, set_criterion):
    if config.model == 'mask2former':
        loss = set_criterion(output['set_output'], target)
    else:
        loss = dense_loss(output['logits'], target, config)
    if output['rock_logits'] is not None:
        loss = loss + config.binary_loss_weight * binary_rock_loss(output['rock_logits'], target)
    return loss

@torch.inference_mode()
def evaluate_model(model, loader, device, config, keep_per_image=False, prediction_dir=None):
    model.eval()
    metrics, details = (SegmentationMetrics(), [])
    if prediction_dir is not None:
        Path(prediction_dir).mkdir(parents=True, exist_ok=True)
    for batch in loader:
        images = batch['image'].to(device)
        context = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' and config.mixed_precision else nullcontext()
        with context:
            output = model(images)
        for index, target in enumerate(batch['native_target']):
            if target is None:
                raise ValueError('Evaluation requires untransformed native targets')
            logits = F.interpolate(output['logits'][index:index + 1].float(), size=target.shape, mode='bilinear', align_corners=False)
            prediction = logits.argmax(1)[0].cpu()
            metrics.update(prediction, target)
            if keep_per_image:
                single = SegmentationMetrics()
                single.update(prediction, target)
                details.append({'id': batch['id'][index], **single.compute()})
            if prediction_dir is not None:
                Image.fromarray(prediction.numpy().astype(np.uint8)).save(Path(prediction_dir) / f'{batch['id'][index]}.png')
    result = metrics.compute()
    if keep_per_image:
        result['per_image'] = details
    return result

def _is_extension(config):
    return any((config.binary_head, config.rock_sample_probability, config.hard_negative_probability, config.crop_mode != 'resize', config.rock_crop_probability, config.loss not in {'cross_entropy', 'set_matching'}, config.class_weights is not None))

def require_completed_baseline(run_dir, manifest_dir=None):
    folder = Path(run_dir)
    if not (folder / 'status.json').exists():
        raise ValueError('Run a real baseline first; baseline status.json is missing')
    status = json.loads((folder / 'status.json').read_text())
    config = ExperimentConfig(**json.loads((folder / 'config.json').read_text()))
    if status.get('state') != 'completed' or not (folder / 'best.pt').exists() or _is_extension(config):
        raise ValueError('A completed, unmodified baseline is required')
    if manifest_dir is not None:
        expected = json.loads((Path(manifest_dir) / 'metadata.json').read_text())['fingerprints']
        actual = json.loads((folder / 'provenance.json').read_text())['manifest_fingerprints']
        if expected != actual:
            raise ValueError('Baseline and experiment must use identical frozen manifests')
    return (folder, config)

def run_training(dataset_root, manifest_dir, config, output_root='outputs', *, resume=False, baseline_run=None, notebook_path=None):
    config.validate()
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', config.run_name):
        raise ValueError('run_name must be a simple folder name')
    if config.require_cuda and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA PyTorch is unavailable. Follow notebook 00 setup; CPU smoke tests are separate.')
    root = find_navcam_root(dataset_root)
    manifest_dir = Path(manifest_dir)
    metadata = json.loads((manifest_dir / 'metadata.json').read_text())
    train_rows, validation_rows = (load_records(manifest_dir, 'train'), load_records(manifest_dir, 'validation'))
    reference_metrics = None
    if _is_extension(config):
        if baseline_run is None:
            raise ValueError('Run basic baseline testing first and provide baseline_run')
        baseline_folder, baseline_config = require_completed_baseline(baseline_run, manifest_dir)
        if (baseline_config.model, baseline_config.image_size, baseline_config.seed) != (config.model, config.image_size, config.seed):
            raise ValueError('Use a baseline with the same model, image size and seed')
        reference_metrics = json.loads((baseline_folder / 'validation_best.json').read_text())
    run_dir = Path(output_root) / config.run_name
    normalized_config = json.loads(json.dumps(config.to_dict()))
    if run_dir.exists() and (not resume):
        raise FileExistsError(f'Run already exists: {run_dir}; choose a unique name or resume=True')
    if resume and (not (run_dir / 'last.pt').exists()):
        raise FileNotFoundError('Cannot resume without last.pt')
    if resume:
        old_config = json.loads((run_dir / 'config.json').read_text())
        provenance = json.loads((run_dir / 'provenance.json').read_text())
        if old_config != normalized_config or provenance['manifest_fingerprints'] != metadata['fingerprints']:
            raise ValueError('Resume requires the original configuration and manifests')
        if provenance['source_fingerprints'] != source_fingerprints():
            raise ValueError('Source changed since this run; use a new run name')
    seed_everything(config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = make_loader(root, train_rows, config, training=True, generator=generator)
    validation_loader = make_loader(root, validation_rows, config)
    model_config = config.changed(pretrained=False) if resume else config
    model = build_model(model_config).to(device)
    backbone_prefixes = ('network.backbone.', 'network.segformer.', 'network.model.pixel_level_module.encoder.')
    backbone, other = ([], [])
    for name, parameter in model.named_parameters():
        (backbone if name.startswith(backbone_prefixes) else other).append(parameter)
    groups = [{'params': backbone, 'lr': config.learning_rate * config.backbone_lr_factor}, {'params': other, 'lr': config.learning_rate}]
    if config.optimizer == 'sgd':
        optimizer = torch.optim.SGD(groups, momentum=0.9, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / config.accumulation_steps)
    total_updates = max(1, config.epochs * updates_per_epoch)
    warmup_updates = config.warmup_epochs * updates_per_epoch

    def learning_rate_factor(step):
        if warmup_updates and step < warmup_updates:
            return max(0.001, (step + 1) / warmup_updates)
        return max(0.0, 1 - (step - warmup_updates) / max(1, total_updates - warmup_updates)) ** 0.9
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and config.mixed_precision)
    criterion = ValidMaskSetLoss(config.mask_points).to(device)
    start_epoch, best_score, stale, best_preserving_rock = (0, -1.0, 0, -1.0)
    history = []
    if resume:
        checkpoint = torch.load(run_dir / 'last.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch, best_score, stale = (checkpoint['epoch'], checkpoint['best_score'], checkpoint['stale'])
        best_preserving_rock = checkpoint['best_preserving_rock']
        history = checkpoint['history']
        _restore_rng(checkpoint['rng'], generator)
    else:
        run_dir.mkdir(parents=True)
        config.save(run_dir / 'config.json')
        write_json(run_dir / 'environment.json', environment_report())
        installed_names = {distribution.metadata.get('Name') for distribution in importlib.metadata.distributions()}
        installed = {name: importlib.metadata.version(name) for name in sorted((n for n in installed_names if n))}
        write_json(run_dir / 'installed_packages.json', installed)
        write_json(run_dir / 'provenance.json', {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'manifest_fingerprints': metadata['fingerprints'], 'source_fingerprints': source_fingerprints(), 'pretraining': model.pretraining, 'baseline_run': str(baseline_run) if baseline_run else None, 'evaluation': 'Dataset-wide confusion matrix at original mask resolution; ignore target 255.', 'paper_reproduction': 'Approximation: explicit V3+ decoder, ImageNet encoder initialization, grouped split, frozen BN statistics, native-resolution scoring.'})
        shutil.copytree(Path(__file__).parent, run_dir / 'source' / 'ai4mars', ignore=shutil.ignore_patterns('__pycache__'))
        if notebook_path is not None and Path(notebook_path).is_file():
            shutil.copy2(notebook_path, run_dir / 'source' / Path(notebook_path).name)
        shutil.copytree(manifest_dir, run_dir / 'manifests')
    write_json(run_dir / 'status.json', {'state': 'training', 'completed_epochs': start_epoch})
    print(f'{config.model} | {device} | {sum((p.numel() for p in model.parameters())):,} parameters')
    print(f'Train {len(train_rows)}; validation {len(validation_rows)}; effective batch {config.batch_size * config.accumulation_steps}')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start_epoch, config.epochs):
            if stale >= config.patience:
                break
            started = time.perf_counter()
            model.train()
            if config.freeze_batch_norm:
                freeze_batch_norm(model)
            optimizer.zero_grad(set_to_none=True)
            loss_sum, image_count, group_has_labels = (0.0, 0, False)
            for step, batch in enumerate(train_loader):
                images, target = (batch['image'].to(device), batch['target'].to(device))
                group_size = min(config.accumulation_steps, len(train_loader) - step // config.accumulation_steps * config.accumulation_steps)
                context = torch.autocast('cuda', dtype=torch.float16) if scaler.is_enabled() else nullcontext()
                with context:
                    output = model(images)
                    loss = _loss(output, target, config, criterion)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss in epoch {epoch + 1}, batch {step + 1}')
                scaler.scale(loss / group_size).backward()
                group_has_labels = group_has_labels or bool((target != 255).any())
                loss_sum += loss.item() * images.shape[0]
                image_count += images.shape[0]
                if (step + 1) % config.accumulation_steps == 0 or step + 1 == len(train_loader):
                    if group_has_labels:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_gradient_norm)
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= previous_scale:
                            scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    group_has_labels = False
            validation = evaluate_model(model, validation_loader, device, config)
            score = validation['miou']
            if score is None:
                raise ValueError('Validation mIoU is undefined; inspect class support')
            improved = score > best_score
            best_score, stale = (score, 0) if improved else (best_score, stale + 1)
            row = {'epoch': epoch + 1, 'training_loss': loss_sum / max(image_count, 1), 'seconds': time.perf_counter() - started, 'learning_rate': optimizer.param_groups[-1]['lr'], 'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else 0.0, **{key: value for key, value in validation.items() if key != 'confusion_matrix'}}
            history.append(row)
            preserving = False
            if reference_metrics is not None:
                preserving = compare_with_baseline(validation, reference_metrics)['preserves_classes_and_improves_rock']
                preserving = preserving and validation['iou_big_rock'] > best_preserving_rock
                if preserving:
                    best_preserving_rock = validation['iou_big_rock']
            checkpoint = {'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'best_score': best_score, 'stale': stale, 'history': history, 'best_preserving_rock': best_preserving_rock, 'rng': _rng_state(generator)}
            temporary = run_dir / 'checkpoint.tmp'
            torch.save(checkpoint, temporary)
            temporary.replace(run_dir / 'last.pt')
            if improved:
                shutil.copy2(run_dir / 'last.pt', run_dir / 'best.pt')
                write_json(run_dir / 'validation_best.json', validation)
            if preserving:
                shutil.copy2(run_dir / 'last.pt', run_dir / 'best_preserving.pt')
                write_json(run_dir / 'validation_best_preserving.json', validation)
            write_json(run_dir / 'history.json', history)
            print(f'Epoch {epoch + 1:03d} | loss {row['training_loss']:.4f} | val mIoU {score:.4f} | rock IoU {validation['iou_big_rock']:.4f} | {row['seconds']:.1f}s', flush=True)
    except BaseException:
        write_json(run_dir / 'status.json', {'state': 'interrupted', 'completed_epochs': len(history), 'resume_note': 'Resume restores the last fully saved epoch; partial epochs repeat.'})
        raise
    write_json(run_dir / 'status.json', {'state': 'completed', 'completed_epochs': len(history), 'best_validation_miou': best_score, 'preserving_checkpoint_available': (run_dir / 'best_preserving.pt').exists()})
    print(f'Saved run: {run_dir}')
    return run_dir

def load_trained_model(run_dir, checkpoint_name='best.pt', device=None):
    run_dir = Path(run_dir)
    if checkpoint_name not in {'best.pt', 'best_preserving.pt', 'last.pt'}:
        raise ValueError('Choose a known checkpoint filename')
    config = ExperimentConfig(**json.loads((run_dir / 'config.json').read_text()))
    model = build_model(config.changed(pretrained=False))
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(run_dir / checkpoint_name, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    return (model.to(device).eval(), config, device)

def evaluate_run(run_dir, dataset_root, manifest_dir, split='validation', *, checkpoint_name='best.pt', save_predictions=False):
    if split not in {'validation', 'm1', 'm2', 'm3'}:
        raise ValueError('Choose validation or an official expert-mask split')
    folder = Path(run_dir)
    fingerprints = json.loads((Path(manifest_dir) / 'metadata.json').read_text())['fingerprints']
    if fingerprints != json.loads((folder / 'provenance.json').read_text())['manifest_fingerprints']:
        raise ValueError('Evaluation manifests differ from training')
    model, config, device = load_trained_model(folder, checkpoint_name)
    root = find_navcam_root(dataset_root)
    rows = load_records(manifest_dir, split)
    evaluation_dir = folder / 'evaluation'
    evaluation_dir.mkdir(exist_ok=True)
    result = evaluate_model(model, make_loader(root, rows, config), device, config, keep_per_image=True, prediction_dir=evaluation_dir / f'{split}_{Path(checkpoint_name).stem}_predictions' if save_predictions else None)
    result.update(split=split, checkpoint=checkpoint_name, checkpoint_sha256=file_hash(folder / checkpoint_name), manifest_fingerprint=fingerprints[split], score_resolution='native_mask', images=len(rows))
    result['paper_comparable'] = False
    write_json(evaluation_dir / f'{split}_{Path(checkpoint_name).stem}.json', result)
    return result
