"""Run the matched ten-epoch M Task 1 G1-6-2 feasibility comparison."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from main import load_local_checkpoint, main as train_detector
from models.graph_local.discovery import DiscoveryPostProcess
from models.ops.functions.ms_deform_attn_func import MSDA, MSDeformAttnFunction
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.run_m_task1_clean_parent import preflight_arm, training_args
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import merge_training, select_images, subset, write_json
from tools.owod.strict_setting import configure_run
from util.misc import collate_fn


def seal_panels(plan, output):
    manifest_path = verified(plan['manifest'])
    manifest, task1 = stage_files(manifest_path, 0)
    _, task2 = stage_files(manifest_path, 1)
    root = resolve_image_root(manifest_path, manifest)
    blocked_ids = set()
    blocked_files = set()
    for path in (verified(plan['fit']), verified(plan['known_holdout']), task1['full_val']):
        for image in read_json(path)['images']:
            blocked_ids.add(alias(image['owod_source_id']))
            blocked_files.add(image['file_name'])
    blocked_hashes = {file_sha256(root / name) for name in sorted(blocked_files)}
    sources = merge_training([read_json(task1['increment_train']), read_json(task2['increment_train'])])
    current = manifest['stages'][1]['classes']
    active = set(manifest['stages'][0]['classes']) | set(current)
    eligible, fingerprints = [], {}
    for row in sources['images']:
        name = row['owod_source_id']
        if alias(name) in blocked_ids:
            continue
        digest = file_sha256(root / row['file_name'])
        if digest in blocked_hashes:
            continue
        eligible.append(row)
        fingerprints[name] = digest
        blocked_hashes.add(digest)
        blocked_ids.add(alias(name))

    eligible_ids = {row['id'] for row in eligible}
    candidates = {**sources, 'images': eligible, 'annotations': [
        row for row in sources['annotations'] if row['image_id'] in eligible_ids
    ]}
    selected = set()
    panels = {}
    for label, count in (('holdout1024', 1024), ('reference128', 128)):
        names = select_images(candidates, count, current, seed=plan['budget']['seed'], excluded=selected)
        selected.update(names)
        path = output / 'seal' / f'{label}.json'
        pin_json(path, subset(candidates, names, active))
        panels[label] = {'path': str(path), 'sha256': file_sha256(path),
                         'image_sha256': {name: fingerprints[name] for name in sorted(names)}}
    return panels


def preflight_panels(plan, output, screening):
    previous = plan.get('previous_preflight')
    if previous is None:
        return seal_panels(plan, output)
    prior_plan_path = verified(previous['plan'])
    prior_plan = read_json(prior_plan_path)
    receipt = read_json(verified(previous['receipt']))
    unchanged = ('protocol', 'task', 'budget', 'instance_mode', 'manifest', 'screening',
                 'fit', 'known_holdout', 'active_classes', 'extension_sha256')
    if (any(prior_plan[key] != plan[key] for key in unchanged)
            or receipt['plan_sha256'] != previous['plan']['sha256']
            or receipt['commit'] != prior_plan['commit'] or receipt['screening'] != screening):
        raise ValueError('The existing held-out seal does not match this preflight')
    for panel in receipt['panels'].values():
        verified(panel)
    return receipt['panels']


def smoke():
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name() != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified RTX 3090 UUID')
    value = torch.rand(1, 4, 1, 8, device='cuda', requires_grad=True)
    shapes = torch.tensor([[2, 2]], device='cuda')
    start = torch.tensor([0], device='cuda')
    locations = torch.rand(1, 2, 1, 1, 2, 2, device='cuda', requires_grad=True)
    attention = torch.rand(1, 2, 1, 1, 2, device='cuda', requires_grad=True)
    result = MSDeformAttnFunction.apply(value, shapes, start, locations, attention, 1)
    result.backward(torch.ones_like(result))
    if not all(tensor.grad is not None and torch.isfinite(tensor.grad).all()
               for tensor in (value, locations, attention)):
        raise RuntimeError('Nonfinite or missing CUDA/MSDA gradients')
    torch.cuda.synchronize()
    print(f'CUDA/MSDA forward and backward passed on {uuid}', flush=True)


@torch.inference_mode()
def evaluate_panels(args, checkpoint, panels):
    device = torch.device('cuda')
    model, _ = load_detector(args, checkpoint, device)
    model.eval()
    known = args.owod_known_class_ids
    post = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal',
                                representative_refill=True)
    reports = {}
    for label, record in panels.items():
        annotation = verified(record)
        dataset = build_calibration_dataset(Path(args.owod_image_root), annotation, args.lightweight)
        predictions = {}
        for samples, targets in DataLoader(dataset, batch_size=2, collate_fn=collate_fn):
            sizes = torch.stack([target['orig_size'] for target in targets]).to(device)
            rows = post(model(samples.to(device)), sizes)
            predictions.update((int(target['image_id']), {k: row[k].cpu() for k in ('scores', 'labels', 'boxes')})
                               for target, row in zip(targets, rows))
        spec = dict(args.owod_evaluation, known_only_screening=False, test_split=label,
                    image_source_ids=[dataset.coco.imgs[i]['owod_source_id'] for i in dataset.ids])
        reports[label] = evaluate_author_benchmark(predictions, dataset.coco, known, [], known, spec)
        if not reports[label].get('unknown_gt'):
            raise ValueError(f'No labeled proxy targets in {label}')
        print(f'{label}: {len(dataset)} images, proxy recall {reports[label]["u_recall"]:.4f}', flush=True)
    return reports


def run_arm(plan, output, preflight, arm):
    args = training_args(plan, 'control', output, 'cuda')
    directory = output / arm / 'increment'
    args.output_dir = str(directory)
    args.g1_6_bank = arm == 'bank'
    args.g1_6_identity = dict(preflight, arm=arm)
    checkpoint = directory / 'checkpoint.pth'
    completed = directory / 'training_complete.json'
    report = output / arm / 'endpoint.json'
    if checkpoint.is_file():
        saved = load_local_checkpoint(checkpoint)
        if getattr(saved['args'], 'g1_6_identity', None) != args.g1_6_identity:
            raise ValueError('Checkpoint does not match the sealed pair')
        del saved
        args.resume = str(checkpoint)
    if not completed.is_file():
        print(f'G1-6-2 training arm: {arm}', flush=True)
        train_detector(args)
    if read_json(completed)['last_epoch'] != args.epochs - 1 or not checkpoint.is_file():
        raise ValueError('Arm did not reach the fixed terminal round')
    identity = dict(preflight, checkpoint_sha256=file_sha256(checkpoint))
    if report.is_file():
        previous = read_json(report)
        if previous['identity'] != identity:
            raise ValueError('Existing report and checkpoint do not match')
        return previous
    if not hasattr(args, 'owod_known_class_ids'):
        configure_run(args)
    with (directory / 'metrics.jsonl').open() as stream:
        final = json.loads(list(stream)[-1])
    evidence = dict(identity=identity, known_ap50=final['test_owod_known_ap50'],
                    pseudo_per_image=final['train_discovery_pseudo_per_image'],
                    injected_per_image=final.get('train_discovery_bank_injected_per_image', 0.),
                    panels=evaluate_panels(args, checkpoint, preflight['panels']))
    write_json(report, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    if (plan['roadmap_id'], plan['protocol'], plan['budget']['epochs'],
            plan['budget']['batch'], plan['budget']['seed'], plan['author_test_evaluations']) != (
            'G1-6-2', 'm-owodb', 10, 2, 42, 0):
        raise ValueError('Unexpected G1-6-2 screening contract')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if commit != plan['commit'] or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']:
        raise ValueError('The source or extension differs from the run plan')
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'preflight.json'
    with FileLock(str(output / 'pair.lock'), timeout=0):
        identity = dict(commit=commit, plan_sha256=cli.plan_sha256, torch_version=str(torch.__version__))
        if cli.preflight:
            screening = preflight_arm(plan, 'control', output)
            if (screening['fit_sha256'] != plan['fit']['sha256']
                    or screening['holdout_sha256'] != plan['known_holdout']['sha256']):
                raise ValueError('The training and known holdout files differ from the run plan')
            candidate = training_args(plan, 'control', output, 'cpu')
            candidate.g1_6_bank = True
            configure_run(candidate)
            pin_json(receipt, dict(**identity, screening=screening,
                                   panels=preflight_panels(plan, output, screening),
                                   previous_preflight=plan.get('previous_preflight')))
            print(f'Sealed holdout panels and CPU preflight: {receipt}', flush=True)
            return
        preflight = read_json(receipt)
        if any(preflight[key] != value for key, value in identity.items()):
            raise ValueError('Preflight receipt differs from this plan')
        image_root = resolve_image_root(verified(plan['manifest']), read_json(Path(plan['manifest']['path'])))
        for record in preflight['panels'].values():
            for image in read_json(verified(record))['images']:
                if file_sha256(image_root / image['file_name']) != record['image_sha256'][image['owod_source_id']]:
                    raise ValueError('A sealed holdout image changed')
        smoke()
        bank = run_arm(plan, output, preflight, 'bank')
        control = run_arm(plan, output, preflight, 'control')
        large = 'holdout1024'
        small = 'reference128'
        checks = dict(
            proxy_gain=bank['panels'][large]['u_recall'] - control['panels'][large]['u_recall'] >= .05,
            reference_regression=bank['panels'][small]['u_recall'] >= control['panels'][small]['u_recall'],
            known_ap=bank['known_ap50'] >= control['known_ap50'] - .01,
            unknown_count=bank['panels'][large]['unknown_predictions'] <=
            1.3 * control['panels'][large]['unknown_predictions'],
            bank_used=bank['injected_per_image'] > 0,
        )
        write_json(output / 'comparison.json', dict(
            **identity, protocol='m-owodb', task=1, formal=False, author_test_evaluations=0,
            arm_endpoint_round=10, late_decay_evaluated=False, checks=checks, passed=all(checks.values()),
            control=control, bank=bank,
        ))


if __name__ == '__main__':
    main()
