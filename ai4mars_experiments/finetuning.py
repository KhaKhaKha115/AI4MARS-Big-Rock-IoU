from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import copy
import json
import math
from pathlib import Path
import shutil
import time
import torch
from torch.nn import functional as F
from ai4mars.data import file_hash, find_navcam_root, load_records
from ai4mars.losses import ValidMaskSetLoss
from ai4mars.models import build_model, freeze_batch_norm
from ai4mars.metrics import compare_with_baseline
from ai4mars.training import environment_report, make_loader, seed_everything, write_json, _restore_rng, _rng_state
from .common import autocast_context, baseline_info, canonical_hash, evaluate_native, experiment_sources, simple_name, validation_loader
from .objectives import OBJECTIVES, supervision_loss, teacher_consistency

@dataclass(frozen=True)
class FineTunePlan:
    total_epochs: int = 10
    screen_epochs: int = 3
    learning_rate_factor: float = 0.1
    scope: str = 'all'
    microbatch: int | None = None
    workers: int | None = None
    teacher_weight: float = 0.0
    teacher_confidence: float = 0.8
    teacher_temperature: float = 2.0
    mask_dense_weight: float = 1.0
    focal_gamma: float = 2.0
    tversky_weight: float = 0.5
    tversky_fp: float = 0.3
    tversky_fn: float = 0.7
    gradient_checkpointing: bool = True
    require_cuda: bool = True

    def validate(self):
        if not isinstance(self.total_epochs, int) or not isinstance(self.screen_epochs, int) or (not 1 <= self.screen_epochs <= self.total_epochs):
            raise ValueError('Require 1 <= screen_epochs <= total_epochs.')
        if not 0 < self.learning_rate_factor <= 1:
            raise ValueError('Choose a positive fine-tuning LR factor no larger than one.')
        if self.scope not in {'all', 'classifier'}:
            raise ValueError('scope must be all or classifier.')
        if self.microbatch is not None and self.microbatch < 1:
            raise ValueError('microbatch must be positive.')
        if self.workers is not None and self.workers < 0:
            raise ValueError('workers must be nonnegative.')
        if self.teacher_weight < 0 or not 0 <= self.teacher_confidence <= 1 or self.teacher_temperature <= 0:
            raise ValueError('Invalid teacher-consistency settings.')
        if self.mask_dense_weight <= 0:
            raise ValueError('The matched Mask2Former auxiliary weight must be positive.')
        if self.focal_gamma < 0 or self.tversky_weight < 0 or self.tversky_fp < 0 or (self.tversky_fn < 0) or (self.tversky_fp + self.tversky_fn <= 0):
            raise ValueError('Invalid focal or Tversky settings.')
        return self

    def to_dict(self):
        return asdict(self)

def fine_tune_config(base, plan, objective, study):
    plan.validate()
    if objective not in OBJECTIVES:
        raise ValueError(f'Choose an objective from {OBJECTIVES}.')
    simple_name(study)
    batch = plan.microbatch or base.batch_size
    effective = base.batch_size * base.accumulation_steps
    if effective % batch:
        raise ValueError('The fine-tuning microbatch must divide the baseline effective batch.')
    return base.changed(method=f'finetune_{study}_{objective}', run_name=f'{base.run_name}_ft_{study}_{objective}', epochs=plan.total_epochs, patience=plan.total_epochs, learning_rate=base.learning_rate * plan.learning_rate_factor, warmup_epochs=0, batch_size=batch, accumulation_steps=effective // batch, workers=base.workers if plan.workers is None else plan.workers, loss='set_matching' if base.model == 'mask2former' else 'cross_entropy' if objective == 'ce' else objective, focal_gamma=plan.focal_gamma, tversky_weight=plan.tversky_weight, tversky_fp=plan.tversky_fp, tversky_fn=plan.tversky_fn, require_cuda=plan.require_cuda)

def set_trainable_scope(model, architecture, scope):
    prefixes = {'deeplabv3plus': 'network.classifier.', 'segformer': 'network.decode_head.classifier.', 'mask2former': 'network.class_predictor.'}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(scope == 'all' or name.startswith(prefixes[architecture]))
    count = sum((p.numel() for p in model.parameters() if p.requires_grad))
    if not count:
        raise ValueError('No classifier parameters matched this architecture.')
    return count

def set_training_mode(model, config, plan):
    if plan.scope == 'classifier':
        model.eval()
    else:
        model.train()
        if config.freeze_batch_norm:
            freeze_batch_norm(model)

def make_optimizer(model, config):
    prefixes = ('network.backbone.', 'network.segformer.', 'network.model.pixel_level_module.encoder.')
    backbone, head = ([], [])
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith(prefixes) else head).append(parameter)
    groups = []
    for parameters, factor in ((backbone, config.backbone_lr_factor), (head, 1.0)):
        if parameters:
            groups.append({'params': parameters, 'lr': config.learning_rate * factor})
    if config.optimizer == 'sgd':
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=config.weight_decay)
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)

def _reference(folder, baseline, model, loader, device, config, fingerprints, checkpoint_hash, sources):
    identity = {'checkpoint_sha256': checkpoint_hash, 'source_fingerprints': sources, 'manifest_fingerprint': fingerprints['validation'], 'evaluation_batch': 1, 'image_size': config.image_size, 'mixed_precision': config.mixed_precision}
    destination = folder / 'baseline_validation.json'
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved['identity'] != identity:
            raise ValueError('The cached baseline reference changed; choose a new study name.')
        return saved['result']
    result = evaluate_native(model, loader, device, config, fingerprints)
    result.update(checkpoint='best.pt', checkpoint_sha256=checkpoint_hash)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(destination, {'identity': identity, 'baseline_run': str(baseline), 'result': result})
    return result

def run_finetuning(dataset_root, manifest_dir, baseline_run, output_root='outputs', *, objective='ce', plan=None, study='losses', stop_epoch=None, resume=True, notebook_path=None, control_run=None):
    plan = (plan or FineTunePlan()).validate()
    baseline, base, fingerprints = baseline_info(baseline_run, manifest_dir)
    config = fine_tune_config(base, plan, objective, study)
    if config.require_cuda and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA is required; select the verified CUDA kernel.')
    stop = plan.screen_epochs if stop_epoch is None else stop_epoch
    if not isinstance(stop, int) or not 1 <= stop <= plan.total_epochs:
        raise ValueError('stop_epoch must be within the fixed fine-tuning horizon.')
    root = find_navcam_root(dataset_root)
    output_root = Path(output_root)
    run_dir = output_root / config.run_name
    sources = experiment_sources()
    initial_hash = file_hash(baseline / 'best.pt')
    control_identity = None
    if control_run is not None:
        control_run = Path(control_run)
        control = json.loads((control_run / 'finetuning.json').read_text())
        matched = ('model', 'image_size', 'seed', 'epochs', 'learning_rate', 'weight_decay', 'optimizer', 'backbone_lr_factor', 'batch_size', 'accumulation_steps')
        if control['initial_checkpoint_sha256'] != initial_hash or control['manifest_fingerprints'] != fingerprints or any((control['config'][key] != config.to_dict()[key] for key in matched)):
            raise ValueError('The control must share initialization, schedule, exposure and manifests.')
        control_history = json.loads((control_run / 'history.json').read_text())
        if len(control_history) < stop:
            raise ValueError('Continue the matched control to the requested epoch before this branch.')
        control_identity = {'run': control_run.name, 'identity_sha256': canonical_hash(control)}
    identity = {'config': json.loads(json.dumps(config.to_dict())), 'plan': plan.to_dict(), 'objective': objective, 'initial_checkpoint_sha256': initial_hash, 'manifest_fingerprints': fingerprints, 'source_fingerprints': sources, 'control': control_identity}
    checkpoint = None
    if run_dir.exists():
        if not resume or not (run_dir / 'last.pt').is_file():
            raise FileExistsError('An existing run requires its last.pt and resume=True.')
        if json.loads((run_dir / 'finetuning.json').read_text()) != identity:
            raise ValueError('Fine-tuning configuration, source, manifests or initial checkpoint changed.')
        checkpoint = torch.load(run_dir / 'last.pt', map_location='cpu', weights_only=True, mmap=True)
        if checkpoint['epoch'] >= stop:
            print(f'{config.run_name}: already saved through epoch {checkpoint['epoch']}.')
            return run_dir
    device = torch.device('cuda' if torch.cuda.is_available() and config.require_cuda else 'cpu')
    seed_everything(config.seed)
    model = build_model(config.changed(pretrained=False))
    initial = torch.load(baseline / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(initial['model'], strict=True)
    initial_epoch = initial['epoch']
    del initial
    if base.model == 'mask2former' and plan.gradient_checkpointing and (plan.scope == 'all'):
        encoder = model.network.model.pixel_level_module.encoder
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    validation = validation_loader(root, manifest_dir, config)
    model.to(device)
    reference_dir = output_root / 'studies' / simple_name(study) / base.run_name
    reference = _reference(reference_dir, baseline, model, validation, device, config, fingerprints, initial_hash, sources)
    teacher = copy.deepcopy(model).eval() if plan.teacher_weight else None
    if teacher is not None:
        teacher.requires_grad_(False)
    trainable = set_trainable_scope(model, config.model, plan.scope)
    seed_everything(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    loader = make_loader(root, load_records(manifest_dir, 'train'), config, training=True, generator=generator)
    optimizer = make_optimizer(model, config)
    updates_per_epoch = math.ceil(len(loader) / config.accumulation_steps)
    horizon = max(1, plan.total_epochs * updates_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / horizon) ** 0.9)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and config.mixed_precision)
    criterion = ValidMaskSetLoss(config.mask_points).to(device)
    start, best_score, stale, best_rock, history = (0, -1.0, 0, -1.0, [])
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start, best_score, stale = (checkpoint['epoch'], checkpoint['best_score'], checkpoint['stale'])
        best_rock, history = (checkpoint['best_preserving_rock'], checkpoint['history'])
        _restore_rng(checkpoint['rng'], generator)
        del checkpoint
    else:
        run_dir.mkdir(parents=True)
        config.save(run_dir / 'config.json')
        write_json(run_dir / 'finetuning.json', identity)
        write_json(run_dir / 'environment.json', environment_report())
        original_provenance = json.loads((baseline / 'provenance.json').read_text())
        pretraining = dict(original_provenance.get('pretraining', {}))
        pretraining['fine_tuning'] = {'initial_checkpoint_sha256': initial_hash, 'plan': plan.to_dict()}
        write_json(run_dir / 'provenance.json', {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'baseline_run': str(baseline), 'initial_checkpoint': 'best.pt', 'initial_checkpoint_sha256': initial_hash, 'initial_checkpoint_epoch': initial_epoch, 'manifest_fingerprints': fingerprints, 'source_fingerprints': sources, 'pretraining': pretraining, 'source_hash_mode': 'SHA256 of Python source with CRLF normalized to LF', 'objective': objective, 'mask2former_objective': 'native set loss plus the matched dense auxiliary' if base.model == 'mask2former' else None, 'evaluation': 'Dataset-wide native-mask confusion matrix; ignore 255; common pixel-weighted CE.', 'schedule': 'Fixed total_epochs horizon; screen pauses do not reset optimizer or schedule.', 'trainable_parameters': trainable})
        import ai4mars
        for package, source in (('ai4mars', Path(ai4mars.__file__).parent), ('ai4mars_experiments', Path(__file__).parent)):
            shutil.copytree(source, run_dir / 'source' / package, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(manifest_dir, run_dir / 'manifests')
        if notebook_path and Path(notebook_path).is_file():
            shutil.copy2(notebook_path, run_dir / 'source' / Path(notebook_path).name)
    write_json(run_dir / 'status.json', {'state': 'training', 'completed_epochs': start})
    print(f'{config.model} | {objective} | {plan.scope} | {device} | {trainable:,} trainable parameters')
    print(f'Baseline epoch {initial_epoch}; fine-tuning epochs {start + 1}..{stop}/{plan.total_epochs}; effective batch {config.batch_size * config.accumulation_steps}')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start, stop):
            started = time.perf_counter()
            set_training_mode(model, config, plan)
            optimizer.zero_grad(set_to_none=True)
            objective_sum, consistency_sum, common_ce_sum, count, valid_count = (0.0, 0.0, 0.0, 0, 0)
            group_has_labels = False
            for step, batch in enumerate(loader):
                images, target = (batch['image'].to(device), batch['target'].to(device))
                group_size = min(config.accumulation_steps, len(loader) - step // config.accumulation_steps * config.accumulation_steps)
                with autocast_context(device, config.mixed_precision):
                    output = model(images)
                    loss = supervision_loss(output, target, config, objective, criterion, plan.mask_dense_weight)
                    consistency = output['logits'].sum() * 0
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_output = teacher(images)
                        consistency = teacher_consistency(output['logits'], teacher_output['logits'], target, plan.teacher_confidence, plan.teacher_temperature)
                        loss = loss + plan.teacher_weight * consistency
                        del teacher_output
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'Nonfinite objective in epoch {epoch + 1}, batch {step + 1}.')
                scaler.scale(loss / group_size).backward()
                labeled = int((target != 255).sum())
                group_has_labels = group_has_labels or bool(labeled)
                with torch.no_grad():
                    common_ce_sum += float(F.cross_entropy(output['logits'].detach().float(), target, ignore_index=255, reduction='sum'))
                valid_count += labeled
                objective_sum += float(loss.detach()) * len(images)
                consistency_sum += float(consistency.detach()) * len(images)
                count += len(images)
                if (step + 1) % config.accumulation_steps == 0 or step + 1 == len(loader):
                    if group_has_labels:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.max_gradient_norm)
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= previous_scale:
                            scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    group_has_labels = False
                del output, loss, consistency, images, target
            result = evaluate_native(model, validation, device, config, fingerprints)
            score = result['miou']
            if score is None:
                raise ValueError('Validation mIoU is undefined.')
            improved = score > best_score
            best_score, stale = (score, 0) if improved else (best_score, stale + 1)
            preserving = compare_with_baseline(result, reference)['preserves_classes_and_improves_rock']
            if control_run is not None:
                preserving = preserving and compare_with_baseline(result, control_history[epoch])['preserves_classes_and_improves_rock']
            better_rock = preserving and result['iou_big_rock'] > best_rock
            if better_rock:
                best_rock = result['iou_big_rock']
            row = {'epoch': epoch + 1, 'training_loss': objective_sum / max(count, 1), 'training_common_ce': common_ce_sum / max(valid_count, 1), 'validation_common_ce': result['common_ce'], 'teacher_consistency': consistency_sum / max(count, 1), 'seconds': time.perf_counter() - started, 'learning_rate': optimizer.param_groups[-1]['lr'], 'train_images': count, 'trainable_parameters': trainable, 'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else 0.0, **{key: value for key, value in result.items() if key not in {'per_image', 'common_ce'}}}
            history.append(row)
            saved = {'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'history': history, 'best_score': best_score, 'stale': stale, 'best_preserving_rock': best_rock, 'rng': _rng_state(generator)}
            temporary = run_dir / 'checkpoint.tmp'
            torch.save(saved, temporary)
            temporary.replace(run_dir / 'last.pt')
            result.update(checkpoint='last.pt', checkpoint_sha256=file_hash(run_dir / 'last.pt'))
            write_json(run_dir / 'validation_last.json', result)
            if improved:
                shutil.copy2(run_dir / 'last.pt', run_dir / 'best.pt')
                write_json(run_dir / 'validation_best.json', dict(result, checkpoint='best.pt'))
                (run_dir / 'evaluation').mkdir(exist_ok=True)
                write_json(run_dir / 'evaluation' / 'validation_best.json', dict(result, checkpoint='best.pt'))
            if better_rock:
                shutil.copy2(run_dir / 'last.pt', run_dir / 'best_preserving.pt')
                write_json(run_dir / 'validation_best_preserving.json', dict(result, checkpoint='best_preserving.pt'))
                (run_dir / 'evaluation').mkdir(exist_ok=True)
                write_json(run_dir / 'evaluation' / 'validation_best_preserving.json', dict(result, checkpoint='best_preserving.pt'))
            if epoch + 1 == plan.screen_epochs:
                write_json(run_dir / 'screen_result.json', dict(result, screen_epoch=plan.screen_epochs))
            write_json(run_dir / 'history.json', history)
            write_json(run_dir / 'status.json', {'state': 'training', 'completed_epochs': epoch + 1})
            print(f'Epoch {epoch + 1:03d} | objective {row['training_loss']:.4f} | val CE {result['common_ce']:.4f} | mIoU {score:.4f} | rock {result['iou_big_rock']:.4f} | {row['seconds']:.1f}s', flush=True)
    except BaseException:
        write_json(run_dir / 'status.json', {'state': 'interrupted', 'completed_epochs': len(history), 'resume_note': 'Resume the last complete fine-tuning epoch; partial epochs repeat.'})
        raise
    write_json(run_dir / 'status.json', {'state': 'completed' if stop == plan.total_epochs else 'screened', 'completed_epochs': len(history), 'best_validation_miou': best_score})
    return run_dir
