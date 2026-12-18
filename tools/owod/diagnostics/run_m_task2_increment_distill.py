"""Isolate old-class distillation over the sealed M Task 2 increment."""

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
from tools.owod.diagnostics.run_m_task2_decoder_distill import AP_METRICS, EXTENSION_SHA, PAIRED_CANDIDATE, holdout_annotations, pin
from tools.owod.diagnostics.run_m_task2_finetune_distill import safe_on_proxies, score
from tools.owod.diagnostics.run_m_task2_score_control import train_phase
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run, validate_checkpoint


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = checked(args.plan, args.plan_sha256)
    control = checked(**run['control'])
    scores = checked(**run['archived_scores'])
    if ((control['status'], control['protocol'], control['task'], control['formal'], control['author_test_evaluations'])
            != ('complete', 'm-owodb', 2, False, 0)):
        raise ValueError('Expected the completed diagnostic M Task 2 control')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    extension = Path(MSDA.__file__).resolve()
    if (gpu not in run['eligible_gpu_uuids'] or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'
            or extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA
            or str(torch.__version__) != control['torch_version']):
        raise ValueError('Use the registered RTX 3090, extension and Torch version')

    output = args.output.resolve()
    with FileLock(str(output / 'run.lock'), timeout=0):
        report = output / 'comparison.json'
        if report.exists():
            raise FileExistsError(report)
        archived_rows = {
            arm: scores['rows'][arm]['increment'] for arm in ('frozen', PAIRED_CANDIDATE)
        }
        if any(row['endpoint'] != control['rows'][arm]['increment']['endpoint']
               for arm, row in archived_rows.items()):
            raise ValueError('Archived evaluation does not match the registered increment checkpoints')
        arm = control['arms'][PAIRED_CANDIDATE]
        command = list(arm['commands']['increment'])
        fit = command.index('--owod-fit-diagnostic')
        source_plan, source_sha = command[fit + 1:fit + 3]
        plan = checked(source_plan, source_sha)
        parent = plan['parent']['fresh_formal_parent']
        if (source_sha != arm['plan_sha256'] or parent['sha256'] != run['parent_sha256']
                or Path(command[command.index('--pretrained') + 1]).resolve() != Path(parent['path']).resolve()
                or plan['adaptation'] != {'localization': 'decoder-bbox', 'distill_class_coef': 4.0}):
            raise ValueError('Archived comparison lost its plan, parent or strong-distillation configuration')
        plan['adaptation']['distill_class_coef'] = 2.0
        fit_plan = output / 'fit-plan.json'
        pin(fit_plan, plan)
        phase_dir = output / 'increment'
        command[command.index('--distill-class-coef') + 1] = '2.0'
        command[command.index('--output_dir') + 1] = str(phase_dir)
        command[fit + 1:fit + 3] = [str(fit_plan), file_sha256(fit_plan)]
        config = get_args_parser().parse_args(command)
        configure_run(config)
        validate_checkpoint(config, load_local_checkpoint(config.pretrained))
        actual = (config.lr, config.lr_backbone, config.lr_drop, config.epochs, config.batch_size, config.seed)
        if actual != (5e-5, 5e-6, 8, 10, 2, 42):
            raise ValueError('The increment optimizer schedule changed')

        manifest = checked(**plan['data_manifest'])
        root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
        _, validation = holdout_annotations(plan, manifest, root)
        annotations = Path(run['control']['path']).parent / 'validation.json'
        if checked(annotations, control['validation_sha256']) != validation:
            raise ValueError('The sealed holdout differs from the archived control')
        identity = dict(
            plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, phase='increment', formal=False,
            author_test_evaluations=0, parent=parent, gpu=gpu, command=command,
            validation_sha256=control['validation_sha256'],
            commit=subprocess.check_output(
                ['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'], text=True).strip(),
        )
        pin(output / 'preflight.json', identity)
        endpoint = train_phase('increment', command, phase_dir)

        previous, current = (stage['classes'] for stage in manifest['stages'][:2])
        order = [row['owod_source_id'] for row in validation['images']]
        spec = dict(manifest['evaluation'], image_source_ids=order, test_split='sealed_m_task2_class_masked')
        dataset, loader = make_loader(root, annotations, batch=2, workers=2)
        candidate = score(endpoint, loader, dataset.coco, spec, previous, current, torch.device('cuda:0'))
        native = candidate['views']['native']['metrics']
        changes = {
            arm: {key: 100 * (native[key] - row['views']['native']['metrics'][key]) for key in AP_METRICS}
            for arm, row in archived_rows.items()
        }
        checks, proxy_passed = safe_on_proxies(candidate, archived_rows['frozen'], run['proxy_gate'])
        gate = run['increment_gate']
        delta = changes['frozen']
        passed = (proxy_passed and delta['current_ap50'] >= gate['current_ap50_min_pp']
                  and delta['previous_ap50'] >= gate['previous_ap50_min_pp']
                  and delta['known_ap50'] >= gate['known_ap50_min_pp'])
        write_json(report, dict(identity, state='complete', validation_images=len(dataset),
                                candidate=candidate, references=archived_rows, delta_pp=changes,
                                proxy_checks=checks, passed=passed))
        print(f'Completed increment distillation control: {changes}, passed={passed}', flush=True)


if __name__ == '__main__':
    main()
