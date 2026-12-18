"""Compare the selected G1-2e recipe and frozen control on sealed Task 2 inputs."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser
from models.graph_local.gnn import load_gnn_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.graph_adaptation import validate_gnn_metadata
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.diagnostics.run_m_task2_masked_distill import ARMS, DECODER, FROZEN, measure
from tools.owod.diagnostics.run_m_task2_score_control import train_phase, verify_commands
from tools.owod.screening_data import verified_fit_path
from tools.owod.strict_setting import configure_run


CANDIDATE = 'known_rank_current_distill'
GATES = {'s-owodb': {'current_ap50': .01, 'previous_ap50': -.01, 'u_recall': -.005, 'wi': .002},
         'm-owodb': {'current_ap50': .012, 'previous_ap50': -.01, 'known_ap50': .005, 'u_recall': 0., 'wi': .002}}
M_HOLDOUT_SHA = '5e54e27d20cb831dd54e72e2f74e9ae63ab28287c12e31b19edbc5264ac9296d'


def registered_cohort(plan):
    if plan['protocol'] == 's-owodb':
        cohort = read_json(verified_fit_path(plan['data_seal']))
        return cohort, cohort['files']['holdout'], {'data_seal': plan['data_seal']}
    cohort = read_json(verified_fit_path(plan['masked_source_plan']))
    if (cohort['protocol'], cohort['task'], cohort['formal']) != ('m-owodb', 2, False):
        raise ValueError('Expected the archived M Task 2 masking plan')
    exclusion = read_json(verified_fit_path(plan['parent_exclusion_seal']))
    holdout = plan['holdout']
    if (holdout['sha256'] != M_HOLDOUT_SHA or holdout['images'] != exclusion['task2_holdout_images']
            or exclusion['screening']['sha256'] != plan['parent_screen']['sha256']
            or any(exclusion['overlap_counts'].values())):
        raise ValueError('M Task 2 holdout must match the zero-overlap parent seal')
    panel = read_json(verified_fit_path(holdout))
    expected = {source for fold in cohort['scoring_folds'].values() for source in fold['sources_and_fingerprints']}
    if {image['owod_source_id'] for image in panel['images']} != expected or len(expected) != holdout['images']:
        raise ValueError('M Task 2 holdout differs from the archived scoring identities')
    cohort['parent_screen'] = plan['parent_screen']
    return cohort, holdout, {key: cohort[key] for key in ('fit_inputs', 'scoring_folds')}


def prepare(plan, cohort, fit_inputs, output):
    template = read_json(verified_fit_path(plan['benchmark_template']))
    commands, plans = {}, {}
    for arm, treatment in ((FROZEN, FROZEN), (CANDIDATE, DECODER)):
        source = plan if plan['protocol'] == 's-owodb' else plan['parents'][arm]
        parent = verified_fit_path(source['checkpoint'])
        gnn = verified_fit_path(source['gnn'])
        localization, inc_coef, ft_coef, ft_lr, _ = ARMS[treatment]
        folders = {'increment': output / arm / 'increment', 'finetune': output / arm / 'finetune'}
        optimization = dict(seed=42, batch_per_gpu=2, weight_decay=1e-4,
                            increment=dict(rounds=10, lr_drop=8, lr=5e-5, backbone_lr=5e-6),
                            balanced_finetune=dict(rounds=4, lr_drop=3, lr=ft_lr, backbone_lr=5e-7))
        adaptation = dict(localization=localization, distill_class_coef=inc_coef,
                          finetune_distill_class_coef=ft_coef, duplicate_novelty_iou=None,
                          current_distill_finetune=arm == CANDIDATE)
        arm_plan = dict(protocol=plan['protocol'], task=2, formal=False, author_test_evaluations=0,
                        data_manifest=cohort['data_manifest'], parent_screen=cohort['parent_screen'],
                        training_class_mask=cohort['training_class_mask'], optimization=optimization,
                        adaptation=adaptation, parent=dict(fresh_formal_parent=source['checkpoint'], parent_gnn=source['gnn']),
                        **fit_inputs)
        path = output / arm / 'plan.json'
        pin(path, arm_plan)
        digest = file_sha256(path)
        options = {}
        for phase, role, coef in (('increment', 'increment', inc_coef), ('finetune', 'balanced_finetune', ft_coef)):
            command, = [row['command'] for row in template['runs'] if row['stage'] == 1 and row['phase'] == phase]
            start = next(index for index, option in enumerate(command) if Path(option).name == 'main.py')
            command = [flag for flag in command[start + 1:] if flag not in (
                '--task2-protected-refill', '--task2-refill-same-class-overlap')]
            duration = optimization[role]
            overrides = {'--output_dir': folders[phase], '--epochs': duration['rounds'], '--lr': duration['lr'],
                         '--lr_backbone': duration['backbone_lr'], '--lr_drop': duration['lr_drop'],
                         '--eval_interval': duration['rounds'], '--graph-localization': localization,
                         '--pretrained': parent if phase == 'increment' else folders['increment'] / 'checkpoint.pth',
                         '--graph-gnn-checkpoint': gnn}
            for flag, value in overrides.items():
                command[command.index(flag) + 1] = str(value)
            if '--owod-screening' in command:
                command[command.index('--owod-screening') + 1] = cohort['parent_screen']['path']
            else:
                command.extend(['--owod-screening', cohort['parent_screen']['path']])
            command.extend(['--skip-eval', '--owod-fit-diagnostic', str(path), digest,
                            '--distill-class-coef', str(coef), '--instance-cache', str(output / 'retrieval')])
            if arm == CANDIDATE and phase == 'finetune':
                command.extend(['--discovery-known-rank-coef', '1.0'])
            options[phase] = command
        plans[arm], commands[arm] = digest, options
    return plans, commands


def gate_result(frozen, candidate, gate, *, check_competence):
    delta = {key: value - frozen[key] for key, value in candidate.items()}
    checks = {key: delta[key] >= minimum for key, minimum in gate.items() if key != 'wi'}
    checks.update(wi=delta['wi'] <= gate['wi'], a_ose=delta['a_ose'] < 0)
    direct = all(checks.values())
    result = dict(delta=delta, checks=checks, passed=direct)
    if check_competence:
        tolerance = dict(current_ap50=delta['current_ap50'] >= .008, known_ap50=delta['known_ap50'] > .005,
                         h_score=delta['h_score'] > 0, u_recall=delta['u_recall'] >= -.01, wi=checks['wi'])
        competent = frozen['known_ap50'] >= .15
        result.update(control_known_ap50_floor=.15, control_competent=competent, direct_pass=direct,
                      tolerance_checks=tolerance, tolerance_pass=all(tolerance.values()),
                      passed=competent and (direct or all(tolerance.values())))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified_fit_path({'path': args.plan, 'sha256': args.plan_sha256}))
    if plan['recipe'] != CANDIDATE or plan['formal'] or plan['protocol'] not in GATES:
        raise ValueError('Expected the registered Task 2 G1-2e selection')
    g1_4c = plan.get('roadmap_id') == 'G1-4c'
    design = plan.get('comparison_design', 'paired_parents')
    if g1_4c and (plan['protocol'] != 'm-owodb' or design not in ('same_parent', 'paired_parents')):
        raise ValueError('Expected a registered M G1-4c parent comparison')
    if plan['protocol'] == 'm-owodb':
        shared_parent = g1_4c and design == 'same_parent'
        for key in ('checkpoint', 'gnn'):
            equal = plan['parents'][FROZEN][key]['sha256'] == plan['parents'][CANDIDATE][key]['sha256']
            if equal != shared_parent:
                raise ValueError(f'Task 2 {key} does not match the registered parent comparison')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified extension in the shared repository root')
    cohort, holdout, fit_inputs = registered_cohort(plan)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    gate = GATES[plan['protocol']]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        plans, commands = prepare(plan, cohort, fit_inputs, output)
        commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                          'rev-parse', 'HEAD'], text=True).strip()
        identity = dict(commit=commit, plan_sha256=args.plan_sha256, author_test_evaluations=0, formal=False,
                        protocol=plan['protocol'], task=2, commands=commands, arm_plans=plans, gate=gate,
                        selection_view='native_representative_refill')
        if g1_4c:
            identity.update(roadmap_id='G1-4c', comparison_design=design)
        preflight = output / 'preflight.json'
        previous = manifest['stages'][0]['classes']
        current = cohort['training_class_mask']['visible_current']
        if args.preflight:
            for arm, phases in commands.items():
                verify_commands(phases, plans[arm])
                fit = get_args_parser().parse_args(phases['increment'])
                configure_run(fit)
                _, metadata = load_gnn_checkpoint(Path(fit.graph_gnn_checkpoint))
                validate_gnn_metadata(metadata, fit, fit.pretrained)
                ft = get_args_parser().parse_args(phases['finetune'])
                configure_run(ft)
                if ft.distill_old_class_ids != (current if arm == CANDIDATE else previous):
                    raise ValueError('Task 2 finetune distillation classes changed')
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('Task 2 run differs from the completed CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1 or (
                torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        panel = verified_fit_path(holdout)
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images']:
            raise ValueError('Task 2 holdout loader lost images')
        protocol_prefix = plan['protocol'][0]
        specification = dict(manifest['evaluation'], test_split=f'sealed_{protocol_prefix}_task2_training_class_mask',
                             duplicate_test_entries=0,
                             image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']])
        rows = {}
        for arm, phases in commands.items():
            for phase, command in phases.items():
                folder = output / arm / phase
                print(f'Running {arm}/{phase}', flush=True)
                endpoint = train_phase(phase, command, folder)
                if phase == 'finetune':
                    scored = folder / 'heldout.json'
                    report = read_json(scored) if scored.exists() else measure(
                        endpoint, loader, dataset, specification, previous, current)
                    if report['endpoint'] != endpoint:
                        raise ValueError('Task 2 heldout report differs from its endpoint')
                    pin(scored, report)
                    rows[arm] = report
        view = identity['selection_view']
        frozen = rows[FROZEN]['views'][view]['metrics']
        result = gate_result(frozen, rows[CANDIDATE]['views'][view]['metrics'], gate, check_competence=g1_4c)
        pin(output / 'comparison.json', dict(identity, status='complete', rows=rows, **result))


if __name__ == '__main__':
    main()
