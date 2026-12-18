"""Run the preregistered native M Task 2 fit without opening its scoring panels."""

from argparse import ArgumentParser
import os
from pathlib import Path

from filelock import FileLock
import torch

from datasets import build_dataset
from main import get_args_parser, load_local_checkpoint, main as train
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run, validate_checkpoint


NATIVE_PLAN = Path('output/formal-v10-m-lr-quarter/m-owodb/seed_42/benchmark_plan.json')


def phase_arguments(plan, plan_path, plan_sha, output):
    baseline = checked(NATIVE_PLAN, plan['original_native_configuration']['sha256'])
    parent = plan['parent']['fresh_formal_parent']['path']
    result = {}
    for phase, role in (('increment', 'increment'), ('finetune', 'balanced_finetune')):
        commands = [row['command'] for row in baseline['runs'] if row['phase'] == phase and row['stage'] == 1]
        command, = commands
        command = command[next(index for index, value in enumerate(command) if Path(value).name == 'main.py') + 1:]
        duration = plan['optimization'][role]
        rounds = str(duration['rounds'])
        values = {'--output_dir': str(output / phase), '--epochs': rounds,
                  '--lr_drop': str(duration.get('lr_drop', duration['rounds'])),
                  '--eval_interval': rounds, '--pretrained': str(Path(parent).resolve()),
                  '--lr': str(duration['lr']), '--lr_backbone': str(duration['backbone_lr'])}
        for option, value in values.items():
            command[command.index(option) + 1] = value
        command.extend(['--skip-eval', '--owod-fit-diagnostic', str(plan_path), plan_sha])
        result[phase] = command
        parent = output / phase / 'checkpoint.pth'
    return result


def verify_commands(commands, plan_sha):
    configured = {}
    for phase, command in commands.items():
        args = get_args_parser().parse_args(command)
        configure_run(args)
        if args.paper_comparable_protocol or not args.skip_eval or args.owod_fit_diagnostic_sha256 != plan_sha:
            raise ValueError(f'Fit-only mode was not activated for {phase}')
        if any(not path.is_absolute() or not path.is_file() for path in map(Path, (args.train_ann, args.val_ann))):
            raise ValueError(f'Fit-only datasets require existing absolute annotation paths: {phase}')
        if len(build_dataset(image_set='train', args=args)) == 0:
            raise ValueError(f'The native {phase} training dataset is empty')
        configured[phase] = args
    checkpoint = load_local_checkpoint(configured['increment'].pretrained)
    validate_checkpoint(configured['increment'], checkpoint)
    return {phase: dict(train=args.train_ann, val=args.val_ann, epochs=args.epochs, batch=args.batch_size,
                        seed=args.seed, eval_disabled=args.skip_eval) for phase, args in configured.items()}


def train_phase(name, command, directory):
    checkpoint = directory / 'checkpoint.pth'
    complete = directory / 'training_complete.json'
    args = get_args_parser().parse_args(command)
    if not complete.is_file():
        if checkpoint.is_file():
            args.resume = str(checkpoint)
        print(f'Fit-only native {name}: {args.epochs} rounds', flush=True)
        train(args)
    status = read_json(complete)
    if status['last_epoch'] != args.epochs - 1:
        raise ValueError(f'{name} did not reach its registered endpoint')
    return dict(checkpoint=str(checkpoint), sha256=file_sha256(checkpoint), epoch=status['last_epoch'])


def main(*, source_commit):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--extension-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 2, False):
        raise ValueError('Expected the registered M Task 2 fit-only plan')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != args.extension_sha256:
        raise ValueError('Use the registered repository CUDA extension')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commands = phase_arguments(plan, args.plan.resolve(), args.plan_sha256, output)
    identity = dict(formal=False, commit=source_commit, plan_sha256=args.plan_sha256,
                    extension_sha256=args.extension_sha256, commands=commands)
    with FileLock(str(output / 'run.lock'), timeout=0):
        preflight = output / 'preflight.json'
        if args.preflight:
            write_json(preflight, dict(identity, settings=verify_commands(commands, args.plan_sha256)))
            print(f'Validated native fit-only commands: {preflight}', flush=True)
            return
        if any(read_json(preflight).get(key) != value for key, value in identity.items()):
            raise ValueError('Fit-only command differs from the completed preflight')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Use one verified idle RTX 3090 by UUID')
        trained = output / 'trained.json'
        if trained.exists():
            raise FileExistsError(trained)
        reports = {phase: train_phase(phase, options, output / phase) for phase, options in commands.items()}
        write_json(trained, dict(identity, endpoints=reports, optimizer_updates=plan['optimization']['total_updates'],
                                 author_test_evaluations=0, heldout_evaluations=0))
