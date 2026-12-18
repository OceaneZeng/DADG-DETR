"""Score the archived Task 2 arms and isolate balanced-finetune distillation."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser, load_local_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import evaluate_views, make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, PAIRED_CANDIDATE, holdout_annotations, pin
from tools.owod.diagnostics.run_m_task2_score_control import train_phase
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run, validate_checkpoint


PROXY = ('proxy_even', 'proxy_odd')


def score(endpoint, loader, coco, spec, previous, current, device):
    if file_sha256(Path(endpoint['checkpoint'])) != endpoint['sha256']:
        raise ValueError('A registered diagnostic checkpoint changed')
    variants = {
        'native': (previous + current, 'focal', 50),
        'no_previous': (current, 'focal', 50),
        'proxy_even': (previous + current[::2], 'focal', 50),
        'proxy_odd': (previous + current[1::2], 'focal', 50),
    }
    model, _ = load_detector(None, Path(endpoint['checkpoint']), device)
    views = evaluate_views(model, loader, coco, variants, spec, previous, current, device, print_freq=64)
    if any(views[fold]['metrics']['unknown_gt'] <= 0 for fold in PROXY):
        raise ValueError('Both class masks must contain proxy ground truth')
    native = views['native']['metrics']
    no_previous = views['no_previous']['metrics']
    return dict(endpoint=endpoint, views=views,
                current_ap50_without_previous_delta_pp=100 * (no_previous['current_ap50'] - native['current_ap50']))


def safe_on_proxies(candidate, frozen, gate):
    checks = {}
    for fold in PROXY:
        new, old = (row['views'][fold]['metrics'] for row in (candidate, frozen))
        checks[fold] = dict(
            u_recall=100 * (new['u_recall'] - old['u_recall']) >= gate['u_recall_min_pp'],
            a_ose=new['a_ose'] - old['a_ose'] <= gate['a_ose_max_increase'],
            wi=new['wi'] - old['wi'] <= gate['wi_max_increase'],
        )
    return checks, all(all(row.values()) for row in checks.values())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = checked(args.plan, args.plan_sha256)
    control = checked(**run['control'])
    if ((control['status'], control['protocol'], control['task'], control['formal'], control['author_test_evaluations'])
            != ('complete', 'm-owodb', 2, False, 0)):
        raise ValueError('Expected a completed diagnostic M Task 2 control')
    gpu = run['gpu_uuid']
    extension = Path(MSDA.__file__).resolve()
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != gpu or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'
            or extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA
            or str(torch.__version__) != control['torch_version']):
        raise ValueError('Use the registered RTX 3090, extension and Torch version')

    output = args.output.resolve()
    with FileLock(str(output / 'run.lock'), timeout=0):
        report_path = output / 'comparison.json'
        if report_path.is_file():
            raise FileExistsError(report_path)
        baseline = control['rows'][PAIRED_CANDIDATE]
        parent = baseline['increment']['endpoint']
        command = list(control['arms'][PAIRED_CANDIDATE]['commands']['finetune'])
        fit = command.index('--owod-fit-diagnostic')
        original_path, original_sha = command[fit + 1:fit + 3]
        plan = checked(original_path, original_sha)
        if (original_sha != control['arms'][PAIRED_CANDIDATE]['plan_sha256']
                or parent['sha256'] != run['parent_sha256']
                or parent['epoch'] != 9 or command[command.index('--pretrained') + 1] != parent['checkpoint']
                or plan['adaptation'] != {'localization': 'decoder-bbox', 'distill_class_coef': 4.0}):
            raise ValueError('The archived command does not match the registered increment parent')

        phase_dir = output / 'finetune'
        plan['finetune_distill_branch'] = dict(plan=original_path, plan_sha256=original_sha,
                                             checkpoint_sha256=parent['sha256'])
        plan['adaptation']['distill_class_coef'] = 2.0
        plan_path = output / 'fit-plan.json'
        pin(plan_path, plan)
        command[command.index('--distill-class-coef') + 1] = '2.0'
        command[command.index('--output_dir') + 1] = str(phase_dir)
        command[fit + 1:fit + 3] = [str(plan_path), file_sha256(plan_path)]
        config = get_args_parser().parse_args(command)
        configure_run(config)
        validate_checkpoint(config, load_local_checkpoint(config.pretrained))
        if (config.lr, config.lr_drop, config.epochs, config.batch_size, config.seed) != (1.5e-5, 3, 4, 2, 42):
            raise ValueError('The balanced-finetune optimizer schedule changed')

        manifest = checked(**plan['data_manifest'])
        root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
        _, validation = holdout_annotations(plan, manifest, root)
        annotations = Path(run['control']['path']).parent / 'validation.json'
        if checked(annotations, control['validation_sha256']) != validation:
            raise ValueError('The 384-image panel differs from the archived sealed holdout')
        previous, current = (stage['classes'] for stage in manifest['stages'][:2])
        order = [row['owod_source_id'] for row in validation['images']]
        spec = dict(manifest['evaluation'], image_source_ids=order, test_split='sealed_m_task2_class_masked')
        dataset, loader = make_loader(root, annotations, batch=2, workers=2)
        device = torch.device('cuda:0')

        identity = dict(plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, formal=False,
                        author_test_evaluations=0, parent=parent, gpu=gpu, command=command,
                        commit=subprocess.check_output(
                            ['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'],
                            text=True).strip())
        pin(output / 'preflight.json', identity)
        scoring = output / 'archived-endpoints.json'
        if not scoring.is_file():
            rows = {}
            for arm in ('frozen', PAIRED_CANDIDATE):
                rows[arm] = {}
                for phase in ('increment', 'finetune'):
                    print(f'Scoring archived {arm}/{phase}', flush=True)
                    rows[arm][phase] = score(control['rows'][arm][phase]['endpoint'],
                                             loader, dataset.coco, spec, previous, current, device)
            write_json(scoring, dict(plan_sha256=args.plan_sha256, rows=rows))
        archived = read_json(scoring)
        if archived['plan_sha256'] != args.plan_sha256:
            raise ValueError('The saved archived endpoint scoring belongs to another plan')
        endpoint = train_phase('finetune', command, phase_dir)
        candidate = score(endpoint, loader, dataset.coco, spec, previous, current, device)

        frozen = archived['rows']['frozen']['finetune']
        strong = archived['rows'][PAIRED_CANDIDATE]['finetune']
        mild_checks, mild_safe = safe_on_proxies(candidate, frozen, run['proxy_gate'])
        strong_checks, strong_safe = safe_on_proxies(strong, frozen, run['proxy_gate'])
        native, reference = (entry['views']['native']['metrics'] for entry in (candidate, strong))
        delta = {key: 100 * (native[key] - reference[key])
                 for key in ('previous_ap50', 'current_ap50', 'known_ap50')}
        gate = run['finetune_gate']
        mild_wins = (mild_safe and delta['current_ap50'] >= gate['current_ap50_min_pp']
                     and delta['previous_ap50'] >= gate['previous_ap50_min_pp']
                     and delta['known_ap50'] > gate['known_ap50_min_pp'])
        winner = 2.0 if mild_wins else 4.0 if strong_safe else None
        write_json(report_path, dict(identity, state='complete', validation_images=len(dataset),
                                     validation_sha256=control['validation_sha256'], archived=archived,
                                     candidate=candidate, delta_vs_distill4_pp=delta,
                                     proxy_checks={'distill2': mild_checks, 'distill4': strong_checks},
                                     winning_finetune_distill=winner))
        print(f'Completed distillation comparison: {delta}; selected coefficient {winner}', flush=True)


if __name__ == '__main__':
    main()
