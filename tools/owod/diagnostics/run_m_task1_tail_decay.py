"""Compare a short diagnostic Task 1 tail from two independent masked prefixes."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from datasets.coco import CocoDetection, make_coco_transforms
from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset, set_seed
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, METRICS, checked_arm_state
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.diagnostics.run_s_task1_fresh_reference import fit, pin_json
from tools.owod.screening_data import write_json


def run(args, plan, seal, commit, gpu):
    manifest_path = verified(plan['manifest']).resolve()
    manifest = checked(**plan['manifest'])
    extension = Path(MSDA.__file__).resolve()
    locked = checked(**plan['locked_parent'])
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or locked['locked_inference_rule'] != 'native_representative_refill'
            or extension.parent != Path.cwd() or file_sha256(extension) != plan['extension_sha256']):
        raise ValueError('Wrong protocol, inference rule or CUDA extension')
    if (seal['state'], seal['formal'], seal['model_forwards'], seal['optimizer_updates']) != ('complete', False, 0, 0):
        raise ValueError('Expected a fixed training-source seal')
    image_root = resolve_image_root(manifest_path, manifest)
    device = torch.device('cuda:0')
    gate = dict(known_ap50_min_pp=1, u_recall_loss_max_pp=.5, a_ose_increase_max=0)
    report = dict(state='running', protocol='m-owodb', task=1, formal=False, proxy_only=True,
                  commit=commit, gpu=gpu, seal_sha256=args.seal_sha256, author_test_evaluations=0,
                  arms={}, paired={}, learning_rate_multipliers={'constant': 1., 'decay': .1},
                  rounds_per_arm=2, optimizer_updates_per_arm=2048, gate=gate)
    pin_json(args.output / 'run-plan.json', report)
    all_sources, all_bytes = set(), set()
    for fold in FOLDS:
        panel = seal['panels'][fold]
        annotation = verified(panel['annotation'])
        payload = checked(**panel['annotation'])
        sources = {row['owod_source_id']: file_sha256(image_root / row['file_name']) for row in payload['images']}
        byte_ids = set(sources.values())
        if (len(sources) != 192 or len(byte_ids) != 192 or sources != panel['source_bytes']
                or sources.keys() & all_sources or byte_ids & all_bytes):
            raise ValueError(f'Sealed panel is changed or duplicated: {fold}')
        all_sources.update(sources)
        all_bytes.update(byte_ids)
        config, prefix, backbone = checked_arm_state(plan, fold, 'control')
        config.device, config.coco_path, config.backbone_weights = 'cpu', str(image_root), str(backbone)
        config.epochs = 10
        transforms = make_coco_transforms('train', lightweight=config.lightweight,
                                          no_augmentation=config.no_augmentation, no_random_crop=config.no_random_crop)
        train = CocoDetection(image_root, verified(plan['fit'][fold]), transforms,
                              return_masks=False, source_objects=True)
        holdout = build_calibration_dataset(image_root, annotation, lightweight=config.lightweight)
        if (len(train), len(holdout), config.batch_size) != (2048, 192, 2):
            raise ValueError(f'Changed fit or scoring budget: {fold}')
        visible = plan['masks'][fold]
        score_entry = dict(source_ids=list(sources), mixed_images=panel['mixed_images'])
        fold_report = report['arms'][fold] = {}
        for arm, multiplier in report['learning_rate_multipliers'].items():
            folder = args.output / fold / arm
            folder.mkdir(parents=True, exist_ok=True)
            endpoint = folder / 'endpoint.json'
            identity = dict(fold=fold, arm=arm, lr_scale=multiplier, commit=commit,
                            prefix=plan['participants'][fold]['control']['checkpoint'], seal_sha256=args.seal_sha256)
            if endpoint.is_file():
                row = read_json(endpoint)
                if row['identity'] != identity or file_sha256(folder / row['checkpoint']) != row['checkpoint_sha256']:
                    raise ValueError(f'Changed completed endpoint: {fold}/{arm}')
            else:
                set_seed(config.seed)
                model, criterion, processors = build(config)
                post = processors['bbox']
                if not model.known_ids == criterion.known_ids == post.known_ids == visible:
                    raise ValueError(f'Changed known-class mask: {fold}')
                print(f'Training {fold}/{arm} from the eighth-round checkpoint, LR scale {multiplier}', flush=True)
                checkpoint = fit(dict(schedule=dict(max_optimizer_steps_per_fold=10240)), identity, config,
                                 model.to(device), criterion.to(device), train, device, folder,
                                 prefix=prefix, lr_scale=multiplier)
                model.eval()
                result = score_fold(f'{fold}-{arm}', model, post, holdout, score_entry, visible,
                                    manifest['evaluation'], device, dict(gate=plan['refill_gate']),
                                    select_native_representative_refill, folder,
                                    test_split='sealed_m_task1_tail_decay_training_source')
                row = dict(identity=identity, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
                           metrics={mode: {k: values[k] for k in METRICS} for mode, values in result['metrics'].items()})
                write_json(endpoint, row)
                del model, criterion, post, processors
            fold_report[arm] = row
            write_json(args.output / 'progress.json', report)
        control, candidate = (fold_report[name]['metrics']['candidate'] for name in ('constant', 'decay'))
        delta = {metric: candidate[metric] - control[metric] for metric in METRICS}
        passed = delta['known_ap50'] >= .01 and delta['u_recall'] >= -.005 and delta['a_ose'] <= 0
        report['paired'][fold] = dict(delta=delta, passed=passed)
        del prefix
    report.update(state='complete', passed=all(row['passed'] for row in report['paired'].values()))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seal = checked(args.seal, args.seal_sha256)
    plan = checked(**seal['plan'])
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one admitted RTX 3090')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        endpoint = args.output / 'comparison.json'
        if endpoint.exists():
            raise FileExistsError(endpoint)
        result = run(args, plan, seal, commit, gpu)
        write_json(endpoint, result)
        print(f'Completed Task 1 diagnostic tail comparison: passed={result["passed"]}', flush=True)


if __name__ == '__main__':
    main()
