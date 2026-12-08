"""Pair the selected G1-2e recipe and frozen control on sealed S Task 2 inputs."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser
from models.graph_local.gnn import load_gnn_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnose_learning import make_loader
from tools.owod.graph_adaptation import validate_gnn_metadata
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.run_m_task2_masked_distill import ARMS, DECODER, FROZEN, measure
from tools.owod.run_m_task2_score_control import train_phase, verify_commands
from tools.owod.screening_data import verified_fit_path
from tools.owod.strict_setting import configure_run


CANDIDATE = 'known_rank_current_distill'
GATE = {'current_ap50': .01, 'previous_ap50': -.01, 'u_recall': -.005, 'wi': .002}


def prepare(plan, seal, output):
    template = read_json(verified_fit_path(plan['benchmark_template']))
    parent = verified_fit_path(plan['checkpoint'])
    gnn = verified_fit_path(plan['gnn'])
    commands, plans = {}, {}
    for arm, treatment in ((FROZEN, FROZEN), (CANDIDATE, DECODER)):
        localization, inc_coef, ft_coef, ft_lr, _ = ARMS[treatment]
        folders = {'increment': output / arm / 'increment', 'finetune': output / arm / 'finetune'}
        optimization = dict(seed=42, batch_per_gpu=2, weight_decay=1e-4,
                            increment=dict(rounds=10, lr_drop=8, lr=5e-5, backbone_lr=5e-6),
                            balanced_finetune=dict(rounds=4, lr_drop=3, lr=ft_lr, backbone_lr=5e-7))
        adaptation = dict(localization=localization, distill_class_coef=inc_coef,
                          finetune_distill_class_coef=ft_coef, duplicate_novelty_iou=None,
                          current_distill_finetune=arm == CANDIDATE)
        arm_plan = dict(protocol='s-owodb', task=2, formal=False, author_test_evaluations=0,
                        data_manifest=seal['data_manifest'],
                        data_seal=plan['data_seal'], parent_screen=seal['parent_screen'],
                        training_class_mask=seal['training_class_mask'], optimization=optimization,
                        adaptation=adaptation, parent=dict(fresh_formal_parent=plan['checkpoint'], parent_gnn=plan['gnn']))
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
            command.extend(['--skip-eval', '--owod-fit-diagnostic', str(path), digest,
                            '--distill-class-coef', str(coef), '--instance-cache', str(output / 'retrieval')])
            if arm == CANDIDATE and phase == 'finetune':
                command.extend(['--discovery-known-rank-coef', '1.0'])
            options[phase] = command
        plans[arm], commands[arm] = digest, options
    return plans, commands


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified_fit_path({'path': args.plan, 'sha256': args.plan_sha256}))
    if plan['recipe'] != CANDIDATE or plan['formal'] or plan['protocol'] != 's-owodb':
        raise ValueError('Expected the registered S Task 2 G1-2e selection')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified extension in the shared repository root')
    seal = read_json(verified_fit_path(plan['data_seal']))
    manifest_path = verified_fit_path(seal['data_manifest'])
    manifest = read_json(manifest_path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        plans, commands = prepare(plan, seal, output)
        commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]),
                                          'rev-parse', 'HEAD'], text=True).strip()
        identity = dict(commit=commit, plan_sha256=args.plan_sha256, author_test_evaluations=0, formal=False,
                        protocol='s-owodb', task=2, commands=commands, arm_plans=plans, gate=GATE,
                        selection_view='native_representative_refill')
        preflight = output / 'preflight.json'
        previous = manifest['stages'][0]['classes']
        current = seal['training_class_mask']['visible_current']
        if args.preflight:
            _, metadata = load_gnn_checkpoint(Path(plan['gnn']['path']))
            for arm, phases in commands.items():
                verify_commands(phases, plans[arm])
                fit = get_args_parser().parse_args(phases['increment'])
                configure_run(fit)
                validate_gnn_metadata(metadata, fit, fit.pretrained)
                ft = get_args_parser().parse_args(phases['finetune'])
                configure_run(ft)
                if ft.distill_old_class_ids != (current if arm == CANDIDATE else previous):
                    raise ValueError('S Task 2 finetune distillation classes changed')
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('The S Task 2 run differs from the completed CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1 or (
                torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        panel = verified_fit_path(seal['files']['holdout'])
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != seal['files']['holdout']['images']:
            raise ValueError('S Task 2 holdout loader lost images')
        specification = dict(manifest['evaluation'], test_split='sealed_s_task2_training_class_mask',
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
                        raise ValueError('S Task 2 heldout report differs from its endpoint')
                    pin(scored, report)
                    rows[arm] = report
        view = identity['selection_view']
        frozen = rows[FROZEN]['views'][view]['metrics']
        delta = {key: value - frozen[key] for key, value in rows[CANDIDATE]['views'][view]['metrics'].items()}
        checks = {key: delta[key] >= GATE[key] for key in ('current_ap50', 'previous_ap50', 'u_recall')}
        checks.update(wi=delta['wi'] <= GATE['wi'], a_ose=delta['a_ose'] < 0)
        pin(output / 'comparison.json', dict(identity, status='complete', rows=rows, delta=delta,
                                             checks=checks, passed=all(checks.values())))


if __name__ == '__main__':
    main()
