"""Compare decoder adaptation and stronger old-class distillation on sealed M Task 2 panels."""
from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median
import subprocess

from filelock import FileLock
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import evaluate_views, make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task2_score_control import phase_arguments, train_phase, verify_commands
from tools.owod.diagnostics.score_m_task2_native_control import observe_current
from tools.owod.screening_data import write_json


SOURCE = Path('output/dual-protocol-reactivation-20261201')
FIT_PLAN = SOURCE / 'm-task2-prospective-native-control/inputs/m-task2-prospective-score-control-preregistration.json'
FIT_PLAN_SHA = 'cb7a5eb46a6b1940c29bebac5aceaca3432c034f2df4544ac529362f1869f8e6'
PARENT_LOCK = SOURCE / 'm-task2-locked-parent-fit-quarantine/parent-lock.json'
PARENT_LOCK_SHA = 'c32b0a5fb4a3d44ea9f5721b790aca612016f1845a7dd270299dc0f1aa7f03bc'
HOLDOUT = SOURCE / 'm-task2-locked-parent-independent-source-audit/materialization.json'
HOLDOUT_SHA = 'd41d4e72c9bdf1babab8923447fd5ddf51f7862015d3e3a6c9462a43055aacfa'
QUARANTINE = SOURCE / 'm-task2-locked-parent-fit-quarantine/fit-quarantine.json'
QUARANTINE_SHA = '21331340f27a258a1f6c17cc4f34f98559a9cfa88e9a4bf8f4a9a525614e6058'
EXTENSION_SHA = 'b0709bf8944b10c0c0e7d479f9c0543b4285dba56e8691a2a06aa48d84903b99'
ARMS = {
    'frozen': ('frozen', 2.0),
    'decoder-bbox': ('decoder-bbox', 2.0),
    'decoder-bbox-strong-distill': ('decoder-bbox', 4.0),
}
STRONG_DISTILL_CONTROL = 'decoder-bbox-strong-distill'
PAIRED_CANDIDATE = 'decoder-bbox-strong-distill-low-finetune-lr'
PAIRED_ARMS = {'frozen': ARMS['frozen'], PAIRED_CANDIDATE: ARMS[STRONG_DISTILL_CONTROL]}
PAIRED_VALIDATION_SHA = '5e54e27d20cb831dd54e72e2f74e9ae63ab28287c12e31b19edbc5264ac9296d'
QUALITY_ARM = 'decoder-bbox-increment-quality'
ENCODER_FFN_ARM = 'decoder-bbox-increment-encoder-ffn'
AP_METRICS = ('previous_ap50', 'current_ap50', 'known_ap50')


def pin(path, document):
    if path.is_file():
        if read_json(path) != document:
            raise ValueError(f'Experiment inputs have changed: {path}')
    else:
        write_json(path, document)


def holdout_annotations(plan, manifest, root):
    locked = checked(PARENT_LOCK, PARENT_LOCK_SHA)
    receipt = checked(HOLDOUT, HOLDOUT_SHA)
    quarantine = checked(QUARANTINE, QUARANTINE_SHA)
    if (locked['state'] != 'locked' or locked['checkpoint']['sha256'] != plan['parent']['fresh_formal_parent']['sha256']
            or locked['official_protocol_manifest']['sha256'] != plan['data_manifest']['sha256']
            or receipt['state'] != 'complete' or not quarantine['passed'] or quarantine['holdout_sha256'] != HOLDOUT_SHA
            or set(quarantine['fit']) != set(plan['fit_inputs'])
            or any(row['byte_overlap'] or row['source_overlap'] or row['images'] != plan['fit_inputs'][role]['images']
                   for role, row in quarantine['fit'].items())):
        raise ValueError('The registered common parent or fit quarantine has changed')
    folds = receipt['folds']
    if set(folds) != {'panel-a', 'panel-b'}:
        raise ValueError('Expected the two sealed training-source panels')
    images, annotations, categories, sources, hashes = [], [], None, set(), set()
    for fold in folds.values():
        payload = checked(fold['path'], fold['sha256'])
        fingerprints = fold['sources_and_fingerprints']
        if (len(payload['images']) != 192 or set(fingerprints) != {row['owod_source_id'] for row in payload['images']}
                or sources & fingerprints.keys() or hashes & set(fingerprints.values())):
            raise ValueError('Validation panel identities overlap or have changed')
        for row in payload['images']:
            if file_sha256(root / row['file_name']) != fingerprints[row['owod_source_id']]:
                raise ValueError(f'Validation image bytes have changed: {row["file_name"]}')
        categories = payload['categories'] if categories is None else categories
        if payload['categories'] != categories:
            raise ValueError('Panels disagree on the released classes')
        sources.update(fingerprints)
        hashes.update(fingerprints.values())
        images.extend(payload['images'])
        panel_annotations = payload['annotations']
        if len({row['id'] for row in panel_annotations}) != len(panel_annotations):
            raise ValueError('Annotation IDs must be unique within each sealed panel')
        # The serializer numbers each panel from one. COCO requires pooled IDs.
        annotations.extend(dict(row, id=index) for index, row in
                           enumerate(panel_annotations, start=len(annotations) + 1))
    known = set(manifest['stages'][1]['active_classes'])
    if (sources & set(manifest['evaluation']['image_source_ids'])
            or {row['category_id'] for row in annotations} != known
            or len({row['id'] for row in images}) != len(images)
            or len({row['id'] for row in annotations}) != len(annotations)):
        raise ValueError('The pooled validation set must have distinct records and only released categories')
    return folds, dict(images=images, annotations=annotations, categories=categories)


def prepare_arms(plan, folds, output, adaptations, cache, *, paired=False):
    optimization = dict(plan['optimization'])
    optimization['total_updates'] = 0
    schedule = (('increment', 10, 8), ('balanced_finetune', 4, 3)) if paired else (
        ('increment', 3, None), ('balanced_finetune', 1, None))
    for phase, rounds, lr_drop in schedule:
        duration = dict(optimization[phase])
        duration.update(rounds=rounds, updates=rounds * duration['updates_per_round'])
        if lr_drop is not None:
            duration['lr_drop'] = lr_drop
        optimization[phase] = duration
        optimization['total_updates'] += duration['updates']
    arms = {}
    for name, (localization, coef) in adaptations.items():
        folder = output / name
        plan_path = folder / 'plan.json'
        arm_optimization = optimization
        if name == PAIRED_CANDIDATE:
            finetune = dict(optimization['balanced_finetune'], lr=1.5e-5)
            arm_optimization = dict(optimization, balanced_finetune=finetune)
        arm_plan = dict(plan, optimization=arm_optimization, scoring_folds=folds,
                        adaptation=dict(localization=localization, distill_class_coef=coef))
        pin(plan_path, arm_plan)
        digest = file_sha256(plan_path)
        commands = phase_arguments(arm_plan, plan_path, digest, folder)
        for options in commands.values():
            options[options.index('--graph-localization') + 1] = localization
            options.extend(['--distill-class-coef', str(coef), '--instance-cache', str(cache)])
        arms[name] = dict(plan_sha256=digest, commands=commands, adaptation=arm_plan['adaptation'])
    return arms


def verify_matched_commands(control, candidate, *, paired=False):
    for phase, original in control['commands'].items():
        updated = list(candidate['commands'][phase])
        allowed = ['--output_dir', '--graph-localization']
        if paired:
            allowed.append('--distill-class-coef')
            if phase == 'finetune':
                allowed.append('--lr')
        for option in allowed:
            updated[updated.index(option) + 1] = original[original.index(option) + 1]
        if phase == 'finetune':
            updated[updated.index('--pretrained') + 1] = original[original.index('--pretrained') + 1]
        start = updated.index('--owod-fit-diagnostic') + 1
        original_start = original.index('--owod-fit-diagnostic') + 1
        updated[start:start + 2] = original[original_start:original_start + 2]
        if updated != original:
            raise ValueError(f'Matched localization comparison changed another {phase} argument')


def measure(ref, dataset, loader, spec, previous, current, known, output):
    path = output / 'heldout.json'
    if path.is_file():
        report = read_json(path)
        if report['checkpoint_sha256'] != ref['sha256']:
            raise ValueError(f'Stale held-out report: {path}')
        return report
    print(f'Scoring {output.parent.name}/{output.name} on {len(dataset)} held-out training images', flush=True)
    device = torch.device('cuda:0')
    model, _ = load_detector(None, Path(ref['checkpoint']), device)
    rows = {}
    report = evaluate_views(model, loader, dataset.coco, {'native': (known, 'focal', 50)}, spec,
                            previous, current, device, include_current_stats=True, print_freq=64,
                            rank_observer=observe_current(dataset.coco, known, current, rows))
    ranks = [row['class_rank'] for row in rows.values() if row['geometry_retained']]
    report.update(checkpoint_sha256=ref['sha256'], current_objects=len(rows), current_with_eligible_box=len(ranks),
                  current_median_class_rank=median(ranks) if ranks else None,
                  current_top50_matches=sum(row['typed_top50'] for row in rows.values()))
    write_json(path, report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    matched = parser.add_mutually_exclusive_group()
    matched.add_argument('--quality-control', nargs=2, metavar=('COMPARISON', 'SHA256'),
                         help='Train the proposal-quality candidate against the archived strong-distill arm')
    matched.add_argument('--encoder-ffn-control', nargs=2, metavar=('COMPARISON', 'SHA256'),
                         help='Train the encoder-FFN candidate against the archived strong-distill arm')
    matched.add_argument('--paired-10-plus-4', action='store_true',
                         help='Run the frozen and strong-distillation pair with the registered 10+4 schedule')
    cli = parser.parse_args()
    output = cli.output.resolve()
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    extension = Path(MSDA.__file__).resolve()
    if (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'
            or extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA):
        raise ValueError('Use the verified RTX 3090 UUID and the pinned server extension')
    plan = checked(FIT_PLAN, FIT_PLAN_SHA)
    manifest = checked(**plan['data_manifest'])
    root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
    if manifest['evaluation']['ap_mode'] != 'integral' or manifest['evaluation']['iou_threshold'] != .5:
        raise ValueError('Expected the verified M-OWODB VOC integral AP50 metric')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        folds, data = holdout_annotations(plan, manifest, root)
        validation = output / 'validation.json'
        pin(validation, data)
        validation_sha = file_sha256(validation)
        if cli.paired_10_plus_4 and validation_sha != PAIRED_VALIDATION_SHA:
            raise ValueError('The 10+4 comparison requires the sealed 384-image validation set')
        comparison = None
        matched_control = cli.quality_control or cli.encoder_ffn_control
        candidate = QUALITY_ARM if cli.quality_control else ENCODER_FFN_ARM
        adaptations, cache = PAIRED_ARMS if cli.paired_10_plus_4 else ARMS, output / 'retrieval'
        if matched_control:
            source_path, source_sha = matched_control
            comparison = checked(source_path, source_sha)
            if (comparison['status'], comparison['protocol'], comparison['task'],
                    comparison['formal'], comparison['author_test_evaluations'],
                    comparison['validation_sha256'], comparison['parent']) != (
                    'complete', 'm-owodb', 2, False, 0, validation_sha, plan['parent']):
                raise ValueError('The matched control differs in protocol, fit parent or sealed holdout')
            control_arm = comparison['arms'][STRONG_DISTILL_CONTROL]
            control_command = control_arm['commands']['increment']
            cache = Path(control_command[control_command.index('--instance-cache') + 1])
            adaptations = {candidate: (candidate, control_arm['adaptation']['distill_class_coef'])}
        arms = prepare_arms(plan, folds, output, adaptations, cache, paired=cli.paired_10_plus_4)
        identity = dict(formal=False, protocol='m-owodb', task=2, commit=commit, gpu=visible,
                        torch_version=str(torch.__version__), extension_sha256=EXTENSION_SHA,
                        validation_sha256=validation_sha, parent=plan['parent'], arms=arms,
                        author_test_evaluations=0, current_gain_min_pp=1, previous_loss_max_pp=1)
        if comparison is not None:
            verify_matched_commands(control_arm, arms[candidate])
            identity.update(control=dict(path=source_path, sha256=source_sha, arm=STRONG_DISTILL_CONTROL),
                            known_gain_min_pp=0)
        if cli.paired_10_plus_4:
            verify_matched_commands(arms['frozen'], arms[PAIRED_CANDIDATE], paired=True)
            identity['comparison_mode'] = 'paired-10-plus-4'
        preflight = output / 'preflight.json'
        if cli.preflight:
            for arm in arms.values():
                verify_commands(arm['commands'], arm['plan_sha256'])
            pin(preflight, identity)
            print(f'Preflight passed: {preflight}', flush=True)
            return
        if read_json(preflight) != identity:
            raise ValueError('Training plan differs from completed preflight')
        result = output / 'comparison.json'
        if result.is_file():
            raise FileExistsError(result)
        previous, current = (stage['classes'] for stage in manifest['stages'][:2])
        known = manifest['stages'][1]['active_classes']
        dataset, loader = make_loader(root, validation, batch=2, workers=2)
        spec = dict(manifest['evaluation'], known_only_screening=True,
                    image_source_ids=[row['owod_source_id'] for row in data['images']])
        report = dict(identity, status='running', rows={})
        for name, arm in arms.items():
            row = report['rows'][name] = {}
            for phase, options in arm['commands'].items():
                folder = output / name / phase
                print(f'Training {name}/{phase}', flush=True)
                ref = train_phase(phase, options, folder)
                row[phase] = dict(endpoint=ref, heldout=measure(ref, dataset, loader, spec, previous, current, known, folder))
                write_json(output / 'progress.json', report)
        if cli.paired_10_plus_4:
            deltas = {}
            for phase in ('increment', 'finetune'):
                control = report['rows']['frozen'][phase]['heldout']['native']['metrics']
                candidate_metrics = report['rows'][PAIRED_CANDIDATE][phase]['heldout']['native']['metrics']
                deltas[phase] = {key: 100 * (candidate_metrics[key] - control[key]) for key in AP_METRICS}
            final = deltas['finetune']
            report.update(status='complete', candidate_minus_frozen_pp=deltas,
                          current_gain_change_after_finetune_pp=final['current_ap50'] - deltas['increment']['current_ap50'],
                          finetune_current_above_frozen=final['current_ap50'] > 0,
                          finetune_previous_below_frozen=final['previous_ap50'] < 0)
            write_json(result, report)
            print(f'Completed the 10+4 comparison: {deltas}. Report: {result}', flush=True)
            return
        if comparison is not None:
            control = comparison['rows'][STRONG_DISTILL_CONTROL]
            metrics = report['rows'][candidate]['finetune']['heldout']['native']['metrics']
            baseline = control['finetune']['heldout']['native']['metrics']
            delta = {key: 100 * (metrics[key] - baseline[key]) for key in AP_METRICS}
            passed = delta['current_ap50'] >= 1 and delta['previous_ap50'] >= -1 and delta['known_ap50'] >= 0
            report.update(status='complete', control_endpoints=control, finetune_delta_vs_control_pp=delta, passed=passed)
            write_json(result, report)
            print(f'Completed {candidate} comparison: {delta}, passed={passed}', flush=True)
            return
        frozen = report['rows']['frozen']['finetune']['heldout']['native']['metrics']
        deltas = {}
        for name in list(ARMS)[1:]:
            metrics = report['rows'][name]['finetune']['heldout']['native']['metrics']
            deltas[name] = {metric: 100 * (metrics[metric] - frozen[metric]) for metric in AP_METRICS}
        passed = {name: row['current_ap50'] >= 1 and row['previous_ap50'] >= -1 for name, row in deltas.items()}
        report.update(status='complete', finetune_delta_vs_frozen_pp=deltas, passed=passed)
        write_json(result, report)
        print(f'Completed screening: {passed}. Report: {result}', flush=True)


if __name__ == '__main__':
    main()
