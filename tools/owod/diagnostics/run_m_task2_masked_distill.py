"""Run the G1-2b shared-parent 10+4 comparison on a sealed M Task 2 class mask."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser
from models.graph_local.discovery import DiscoveryPostProcess
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import select_native_representative_refill
from tools.owod.diagnostics.run_m_task2_decoder_distill import (
    EXTENSION_SHA, FIT_PLAN, FIT_PLAN_SHA, PAIRED_VALIDATION_SHA, holdout_annotations, pin,
)
from tools.owod.diagnostics.run_m_task2_score_control import phase_arguments, train_phase, verify_commands
from tools.owod.screening_data import m_task2_fit_files, subset, write_json


FROZEN = 'frozen'
DECODER = 'decoder-bbox-distill'
DUP05 = 'decoder-bbox-distill-dup05'
ARMS = {
    FROZEN: ('frozen', 2., 2., 5e-6, None),
    DECODER: ('decoder-bbox', 4., 2., 1.5e-5, None),
    DUP05: ('decoder-bbox', 4., 2., 1.5e-5, .5),
}
VIEWS = ('native', 'native_representative_refill')
GATE = dict(current_ap50=.02, previous_ap50=-.01, u_recall=-.005, wi=.002)


def prepare(output):
    base = checked(FIT_PLAN, FIT_PLAN_SHA)
    manifest_path = Path(base['data_manifest']['path']).resolve()
    manifest = checked(**base['data_manifest'])
    root = resolve_image_root(manifest_path, manifest)
    folds, validation = holdout_annotations(base, manifest, root)
    previous, current = (stage['classes'] for stage in manifest['stages'][:2])
    mask = dict(visible_current=current[::2], hidden_current=current[1::2])
    visible = mask['visible_current']
    known = previous + visible
    panel = output / 'validation.json'
    pin(panel, validation)
    if (file_sha256(panel) != PAIRED_VALIDATION_SHA or len(previous) != 20 or len(visible) != 10
            or {row['category_id'] for row in validation['annotations'] if not row.get('difficult', 0)}
            != set(previous + current)):
        raise ValueError('Expected the sealed G0-1 panel with support for all Task 2 classes')

    _, official = stage_files(manifest_path, 1)
    _, original_files = m_task2_fit_files(manifest, official, FIT_PLAN, FIT_PLAN_SHA)
    fit_inputs = {}
    for key, role, allowed, budget in (('increment_train', 'increment', visible, 4096),
                                       ('train', 'balanced_finetune', known, 1743)):
        data = checked(original_files[key], base['fit_inputs'][role]['sha256'])
        names = {image['owod_source_id'] for image in data['images']}
        if len(names) != budget:
            raise ValueError(f'{role} no longer has its registered image count')
        masked = subset(data, names, allowed)
        masked['categories'] = [row for row in data['categories'] if row['id'] in allowed]
        path = output / 'inputs' / f'{role}.json'
        pin(path, masked)
        fit_inputs[role] = dict(path=str(path), sha256=file_sha256(path), images=budget,
                                hidden_annotations_removed=len(data['annotations']) - len(masked['annotations']),
                                class_annotation_counts={str(label): count for label, count in sorted(Counter(
                                    row['category_id'] for row in masked['annotations']).items())})

    commands, plans = {}, {}
    for arm, (localization, inc, ft, ft_lr, duplicate) in ARMS.items():
        folder = output / arm
        optimization = dict(base['optimization'])
        if (optimization['seed'], optimization['batch_per_gpu']) != (42, 2):
            raise ValueError('Expected G0-1 seed and per-GPU batch size')
        for role, rounds, drop, lr in (('increment', 10, 8, 5e-5), ('balanced_finetune', 4, 3, ft_lr)):
            duration = dict(optimization[role], rounds=rounds, lr_drop=drop, lr=lr)
            duration['updates'] = rounds * duration['updates_per_round']
            optimization[role] = duration
        optimization['total_updates'] = sum(optimization[role]['updates'] for role in fit_inputs)
        adaptation = dict(localization=localization, distill_class_coef=inc,
                          finetune_distill_class_coef=ft, duplicate_novelty_iou=duplicate)
        plan = dict(base, fit_inputs=fit_inputs, optimization=optimization, scoring_folds=folds,
                    training_class_mask=mask, adaptation=adaptation)
        path = folder / 'plan.json'
        pin(path, plan)
        digest = file_sha256(path)
        options = phase_arguments(plan, path, digest, folder)
        for phase, coef in (('increment', inc), ('finetune', ft)):
            command = options[phase]
            command[command.index('--graph-localization') + 1] = localization
            command.extend(['--distill-class-coef', str(coef), '--instance-cache', str(output / 'retrieval')])
        commands[arm] = options
        plans[arm] = dict(sha256=digest, adaptation=adaptation, optimization=optimization)

    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                      'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, formal=False, protocol='m-owodb', task=2, author_test_evaluations=0,
                    torch_version=str(torch.__version__), extension_sha256=EXTENSION_SHA,
                    training_class_mask=mask, fit_inputs=fit_inputs,
                    validation_sha256=PAIRED_VALIDATION_SHA, validation_images=len(validation['images']),
                    parent=base['parent'], gate=GATE, arms=plans, commands=commands)
    evaluation = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask',
                      duplicate_test_entries=0,
                      image_source_ids=[row['owod_source_id'] for row in validation['images']])
    return identity, root, panel, evaluation, previous, visible


@torch.inference_mode()
def measure(endpoint, loader, dataset, specification, previous, current):
    device = torch.device('cuda:0')
    model, _ = load_detector(None, Path(endpoint['checkpoint']), device)
    model.eval()
    known = previous + current
    if model.known_ids != known:
        raise ValueError('The endpoint was trained with a different known class scope')
    post = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal')
    predictions = {view: {} for view in VIEWS}
    redundant, refilled = 0, 0
    for step, (samples, targets) in enumerate(loader, 1):
        target, = targets
        size = target['orig_size'].to(device)
        outputs = model(samples.to(device))
        canonical = post(outputs, size.reshape(1, 2))[0]
        native, refill, selection = select_native_representative_refill(post, outputs, size, known, canonical)
        image = int(target['image_id'])
        predictions['native'][image], predictions['native_representative_refill'][image] = native, refill
        redundant += selection['redundant_native_slots']
        refilled += selection['changed']
        if step == 1 or step % 64 == 0:
            print(f'Evaluating sealed panel {step}/{len(dataset)}', flush=True)
    report = {}
    for view, rows in predictions.items():
        metrics = evaluate_author_benchmark(rows, dataset.coco, known, previous, current, specification)
        if not metrics['unknown_gt']:
            raise ValueError('The scoring panel has no hidden Current instances')
        counts = Counter(label for row in rows.values() for label in row['labels'].tolist())
        report[view] = dict(metrics=metrics, previous_slots=sum(counts[label] for label in previous),
                            current_slots=sum(counts[label] for label in current), unknown_slots=counts[91])
    return dict(endpoint=endpoint, views=report, redundant_native_slots=redundant, refilled_slots=refilled)


def select(rows):
    final = {arm: phases['finetune'] for arm, phases in rows.items()}
    checks, deltas = {}, {}
    for arm in (DECODER, DUP05):
        checks[arm], deltas[arm] = {}, {}
        for view in VIEWS:
            new, old = (final[key]['views'][view]['metrics'] for key in (arm, FROZEN))
            delta = {key: new[key] - old[key] for key in (*GATE, 'known_ap50', 'a_ose', 'unknown_precision')}
            deltas[arm][view] = delta
            checks[arm][view] = dict(current_ap50=delta['current_ap50'] >= GATE['current_ap50'],
                                     previous_ap50=delta['previous_ap50'] >= GATE['previous_ap50'],
                                     u_recall=delta['u_recall'] >= GATE['u_recall'],
                                     wi=delta['wi'] <= GATE['wi'], a_ose=delta['a_ose'] < 0)
    passes = {arm: all(all(view.values()) for view in result.values()) for arm, result in checks.items()}
    dup_checks = dict(redundant_native_slots=final[DUP05]['redundant_native_slots'] <
                      final[DECODER]['redundant_native_slots'])
    for view in VIEWS:
        dup, control = (final[arm]['views'][view]['metrics'] for arm in (DUP05, DECODER))
        dup_checks[view] = dict(a_ose=dup['a_ose'] < control['a_ose'],
                                unknown_precision=dup['unknown_precision'] > control['unknown_precision'],
                                current_ap50=dup['current_ap50'] >= control['current_ap50'],
                                u_recall=dup['u_recall'] >= control['u_recall'])
    dup_benefit = dup_checks['redundant_native_slots'] and all(all(dup_checks[view].values()) for view in VIEWS)
    winner = DUP05 if passes[DUP05] and dup_benefit else DECODER if passes[DECODER] else None
    return dict(winner=winner, checks_vs_frozen=checks, deltas_vs_frozen=deltas, dup05_vs_decoder=dup_checks)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the pinned CUDA extension in the shared repository root')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    preflight = output / 'preflight.json'
    with FileLock(str(output / 'run.lock'), timeout=0):
        identity, root, panel, specification, previous, current = prepare(output)
        if args.preflight:
            for arm, commands in identity['commands'].items():
                verify_commands(commands, identity['arms'][arm]['sha256'])
            pin(preflight, identity)
            print(f'Validated the three masked training arms: {preflight}', flush=True)
            return
        if read_json(preflight) != identity:
            raise ValueError('Training inputs differ from CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind a verified idle RTX 3090 by UUID')
        result = output / 'comparison.json'
        if result.is_file():
            raise FileExistsError(result)
        dataset, loader = make_loader(root, panel, batch=1, workers=2)
        rows = {}
        for arm, commands in identity['commands'].items():
            rows[arm] = {}
            for phase, command in commands.items():
                folder = output / arm / phase
                print(f'Running {arm}/{phase}', flush=True)
                endpoint = train_phase(phase, command, folder)
                report = folder / 'heldout.json'
                if report.exists():
                    row = read_json(report)
                    if row['endpoint'] != endpoint:
                        raise ValueError(f'Stale held-out evaluation: {report}')
                else:
                    row = measure(endpoint, loader, dataset, specification, previous, current)
                    pin(report, row)
                rows[arm][phase] = row
        write_json(result, dict(identity, status='complete', gpu=gpu, rows=rows, decision=select(rows)))
        print(f'Completed G1-2b: {result}', flush=True)


if __name__ == '__main__':
    main()
