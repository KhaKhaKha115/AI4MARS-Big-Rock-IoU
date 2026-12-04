from dataclasses import replace
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from ai4mars.config import ExperimentConfig
from ai4mars.metrics import compare_with_baseline
from ai4mars.training import write_json
from .common import simple_name
from .finetuning import fine_tune_config, run_finetuning
from .objectives import OBJECTIVES

def run_path(baseline, output_root, plan, objective='ce', study='losses'):
    base = ExperimentConfig(**json.loads((Path(baseline) / 'config.json').read_text()))
    return Path(output_root) / fine_tune_config(base, plan, objective, study).run_name

def run_loss_screen(baseline, dataset_root, manifest_dir, output_root, plan, *, study='losses', notebook_path=None):
    paths = []
    for objective in OBJECTIVES:
        control = paths[0] if paths else None
        paths.append(run_finetuning(dataset_root, manifest_dir, baseline, output_root, objective=objective, plan=plan, study=study, stop_epoch=plan.screen_epochs, control_run=control, notebook_path=notebook_path))
    return paths

def summarize_runs(runs, *, phase='screen', control_label='ce'):
    if phase not in {'screen', 'final'}:
        raise ValueError('phase must be screen or final.')
    filename = 'screen_result.json' if phase == 'screen' else 'validation_last.json'
    results, rows = ({}, [])
    for label, path in runs.items():
        path = Path(path)
        if (path / filename).exists():
            result = json.loads((path / filename).read_text())
            epoch = result.get('screen_epoch')
            if epoch is None:
                epoch = len(json.loads((path / 'history.json').read_text()))
            results[label] = (result, epoch, path)
    control = results.get(control_label)
    for label, (result, epoch, path) in results.items():
        identity = json.loads((path / 'finetuning.json').read_text())
        study = identity['config']['method'].removeprefix('finetune_').removesuffix('_' + identity['objective'])
        baseline_name = identity['config']['run_name'].split('_ft_', 1)[0]
        reference_path = path.parent / 'studies' / study / baseline_name / 'baseline_validation.json'
        reference = json.loads(reference_path.read_text())['result']
        base_verdict = compare_with_baseline(result, reference)
        matched = control is not None and epoch == control[1]
        against_control = compare_with_baseline(result, control[0]) if matched else None
        acceptable = base_verdict['preserves_classes_and_improves_rock'] and (label == control_label or (matched and against_control['preserves_classes_and_improves_rock']))
        rows.append({'branch': label, 'epoch': epoch, 'matched_control_epoch': matched, 'miou': result['miou'], **{key: value for key, value in result.items() if key.startswith('iou_')}, 'common_ce': result['common_ce'], 'passes_baseline': base_verdict['preserves_classes_and_improves_rock'], 'passes_control': bool(against_control and against_control['preserves_classes_and_improves_rock']), 'eligible': bool(acceptable), **{f'delta_baseline_{key}': value for key, value in base_verdict['deltas'].items()}})
    return pd.DataFrame(rows)

def loss_summary(baseline, output_root, plan, *, study='losses', phase='screen'):
    runs = {objective: run_path(baseline, output_root, plan, objective, study) for objective in OBJECTIVES}
    return summarize_runs(runs, phase=phase)

def select_loss(baseline, output_root, plan, *, study='losses'):
    table = loss_summary(baseline, output_root, plan, study=study)
    if len(table) != len(OBJECTIVES) or set(table['epoch']) != {plan.screen_epochs}:
        raise ValueError('Complete all three matched screens before selecting a loss.')
    identities = [json.loads((run_path(baseline, output_root, plan, objective, study) / 'finetuning.json').read_text()) for objective in OBJECTIVES]
    reference = identities[0]
    for identity in identities[1:]:
        if any((identity[key] != reference[key] for key in ('plan', 'initial_checkpoint_sha256', 'manifest_fingerprints', 'source_fingerprints'))):
            raise ValueError('Loss branches do not share a matched experiment protocol.')
    eligible = table[table['eligible']]
    chosen = None if eligible.empty else eligible.sort_values(['iou_big_rock', 'miou', 'branch'], ascending=[False, False, True]).iloc[0]['branch']
    result = {'selection_split': 'validation', 'screen_epoch': plan.screen_epochs, 'objective': chosen, 'status': 'selected' if chosen else 'no_preserving_improvement', 'initial_checkpoint_sha256': reference['initial_checkpoint_sha256'], 'rule': 'Improve rock IoU while preserving mIoU and other class IoUs against baseline and matched CE control.'}
    folder = Path(output_root) / 'studies' / simple_name(study) / Path(baseline).name
    path = folder / 'screen_selection.json'
    if path.exists() and json.loads(path.read_text()) != result:
        raise FileExistsError('The saved screen selection differs; use a separate study name.')
    write_json(path, result)
    return result

def continue_loss(baseline, dataset_root, manifest_dir, output_root, plan, *, study='losses', notebook_path=None):
    selection = select_loss(baseline, output_root, plan, study=study)
    if selection['objective'] is None:
        print('No branch passed preservation; the baseline remains the selected model.')
        return []
    control = run_finetuning(dataset_root, manifest_dir, baseline, output_root, plan=plan, study=study, objective='ce', stop_epoch=plan.total_epochs, notebook_path=notebook_path)
    if selection['objective'] == 'ce':
        return [control]
    winner = run_finetuning(dataset_root, manifest_dir, baseline, output_root, plan=plan, study=study, objective=selection['objective'], stop_epoch=plan.total_epochs, control_run=control, notebook_path=notebook_path)
    return [control, winner]

def run_paired_study(baseline, dataset_root, manifest_dir, output_root, plan, *, kind='classifier', stop_epoch=None, notebook_path=None):
    if kind == 'classifier':
        control_plan = replace(plan, scope='all', teacher_weight=0)
        treatment_plan = replace(plan, scope='classifier', teacher_weight=0)
    elif kind == 'teacher':
        control_plan = replace(plan, scope='all', teacher_weight=0)
        treatment_plan = replace(plan, scope='all')
        if treatment_plan.teacher_weight <= 0:
            raise ValueError('The teacher treatment requires a positive teacher weight.')
    else:
        raise ValueError('Choose classifier or teacher.')
    control = run_finetuning(dataset_root, manifest_dir, baseline, output_root, plan=control_plan, study=f'{kind}_control', stop_epoch=stop_epoch, notebook_path=notebook_path)
    treatment = run_finetuning(dataset_root, manifest_dir, baseline, output_root, plan=treatment_plan, study=f'{kind}_treatment', stop_epoch=stop_epoch, notebook_path=notebook_path, control_run=control)
    return {'ce': control, kind: treatment}

def paired_paths(baseline, output_root, plan, kind):
    control_plan = replace(plan, scope='all', teacher_weight=0)
    treatment_plan = replace(plan, scope='classifier', teacher_weight=0) if kind == 'classifier' else replace(plan, scope='all')
    return {'ce': run_path(baseline, output_root, control_plan, study=f'{kind}_control'), kind: run_path(baseline, output_root, treatment_plan, study=f'{kind}_treatment')}

def plot_run_comparison(runs, title, destination=None):
    histories = {label: pd.DataFrame(json.loads((Path(folder) / 'history.json').read_text())) for label, folder in runs.items() if (Path(folder) / 'history.json').exists()}
    if not histories:
        print(f'{title}: no fine-tuning results yet.')
        return None
    figure, axes = plt.subplots(1, 4, figsize=(19, 4))
    columns = [('training_loss', 'Training objective; scales differ'), ('validation_common_ce', 'Common validation CE'), ('iou_big_rock', 'Validation big-rock IoU'), ('miou', 'Validation mIoU')]
    for axis, (column, label) in zip(axes, columns):
        for branch, frame in histories.items():
            axis.plot(frame['epoch'], frame[column], marker='o', label=branch)
        axis.set(xlabel='Fine-tuning epoch', title=label)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(title)
    figure.tight_layout()
    if destination:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=140)
    return figure

def plot_loss_comparisons(baselines, output_root, plan, *, study='losses'):
    figures = []
    for model, baseline in baselines.items():
        if not (Path(baseline) / 'config.json').is_file():
            print(f'{model}: no baseline configuration yet.')
            continue
        runs = {objective: run_path(baseline, output_root, plan, objective, study) for objective in OBJECTIVES}
        figure = plot_run_comparison(runs, model, Path(output_root) / 'studies' / study / Path(baseline).name / 'loss_comparison.png')
        if figure is not None:
            figures.append(figure)
    return figures

def plot_selected_losses(baselines, output_root, plan, *, study='losses'):
    figures = []
    for model, baseline in baselines.items():
        folder = Path(output_root) / 'studies' / study / Path(baseline).name
        selection_path = folder / 'screen_selection.json'
        if not selection_path.exists():
            print(f'{model}: no frozen screen selection yet.')
            continue
        selection = json.loads(selection_path.read_text())
        if selection['objective'] is None:
            print(f'{model}: no preserving loss improvement; keep the baseline.')
            continue
        objective = selection['objective']
        path = run_path(baseline, output_root, plan, objective, study)
        frame = pd.DataFrame(json.loads((path / 'history.json').read_text()))
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(frame['epoch'], frame['training_loss'], marker='o')
        axes[0].set(title=f'{objective}: training objective', xlabel='Fine-tuning epoch')
        axes[1].plot(frame['epoch'], frame['training_common_ce'], label='Training CE')
        axes[1].plot(frame['epoch'], frame['validation_common_ce'], label='Validation CE')
        axes[1].set(title='Common CE', xlabel='Fine-tuning epoch')
        axes[1].legend()
        for axis in axes:
            axis.grid(alpha=0.25)
        figure.suptitle(f'{model}: screen-selected {objective}; selection uses class IoUs')
        figure.tight_layout()
        figure.savefig(folder / 'selected_loss.png', dpi=140)
        figures.append(figure)
    return figures
