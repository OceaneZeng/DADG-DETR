"""Compare one balanced-finetune learning rate from a verified M Task 2 increment."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser, load_local_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.diagnostics.run_m_task2_decoder_distill import AP_METRICS, EXTENSION_SHA, holdout_annotations, measure, pin
from tools.owod.diagnostics.run_m_task2_score_control import train_phase
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run, validate_checkpoint


CONTROL_ARM = 'decoder-bbox-strong-distill'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--control-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lr', type=float, required=True)
    args = parser.parse_args()
    control = checked(args.control, args.control_sha256)
    if (control['status'], control['protocol'], control['task'], control['formal'],
            control['author_test_evaluations']) != ('complete', 'm-owodb', 2, False, 0):
        raise ValueError('Expected the completed diagnostic-only M Task 2 comparison')
    extension = Path(MSDA.__file__).resolve()
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA
            or not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use one admitted RTX 3090 and the registered CUDA extension')

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        report_path = output / 'comparison.json'
        if report_path.exists():
            raise FileExistsError(report_path)
        baseline = control['rows'][CONTROL_ARM]
        increment = baseline['increment']['endpoint']
        command = list(control['arms'][CONTROL_ARM]['commands']['finetune'])
        fit = command.index('--owod-fit-diagnostic')
        original_path = Path(command[fit + 1])
        original_sha = command[fit + 2]
        plan = checked(original_path, original_sha)
        if (original_sha != control['arms'][CONTROL_ARM]['plan_sha256']
                or command[command.index('--pretrained') + 1] != increment['checkpoint']):
            raise ValueError('The archived finetune command lost its original plan or increment endpoint')
        original_lr = plan['optimization']['balanced_finetune']['lr']
        plan['finetune_lr_branch'] = dict(plan=str(original_path), plan_sha256=original_sha,
                                         checkpoint_sha256=increment['sha256'])
        plan['optimization']['balanced_finetune']['lr'] = args.lr
        plan_path = output / 'plan.json'
        pin(plan_path, plan)
        phase_dir = output / 'finetune'
        command[command.index('--lr') + 1] = str(args.lr)
        command[command.index('--output_dir') + 1] = str(phase_dir)
        command[fit + 1:fit + 3] = [str(plan_path), file_sha256(plan_path)]

        config = get_args_parser().parse_args(command)
        configure_run(config)
        validate_checkpoint(config, load_local_checkpoint(config.pretrained))
        manifest = checked(**plan['data_manifest'])
        root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
        _, validation = holdout_annotations(plan, manifest, root)
        annotations = args.control.parent / 'validation.json'
        if checked(annotations, control['validation_sha256']) != validation:
            raise ValueError('The pooled holdout differs from the archived control')
        source = Path(__file__).resolve().parents[3]
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        identity = dict(formal=False, protocol='m-owodb', task=2, commit=commit, gpu=gpu,
                        control_sha256=args.control_sha256, common_increment=increment,
                        validation_sha256=control['validation_sha256'], author_test_evaluations=0,
                        control_lr=original_lr, candidate_lr=args.lr, command=command)
        pin(output / 'preflight.json', identity)
        endpoint = train_phase('finetune', command, phase_dir)

        previous, current = (stage['classes'] for stage in manifest['stages'][:2])
        known = manifest['stages'][1]['active_classes']
        dataset, loader = make_loader(root, annotations, batch=2, workers=2)
        spec = dict(manifest['evaluation'], known_only_screening=True,
                    image_source_ids=[row['owod_source_id'] for row in validation['images']])
        heldout = measure(endpoint, dataset, loader, spec, previous, current, known, phase_dir)
        control_metrics = baseline['finetune']['heldout']['native']['metrics']
        candidate_metrics = heldout['native']['metrics']
        delta = {key: 100 * (candidate_metrics[key] - control_metrics[key]) for key in AP_METRICS}
        passed = delta['current_ap50'] >= 1 and delta['previous_ap50'] >= -1 and delta['known_ap50'] >= 0
        write_json(report_path, dict(identity, status='complete', control=baseline['finetune'],
                                     candidate=dict(endpoint=endpoint, heldout=heldout),
                                     delta_vs_control_pp=delta, passed=passed))
        print(f'Completed balanced-finetune comparison: {delta}, passed={passed}', flush=True)


if __name__ == '__main__':
    main()
