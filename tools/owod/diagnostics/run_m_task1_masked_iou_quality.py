"""Run a registered M Task 1 comparison on sealed masked folds."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.coco import CocoDetection, make_coco_transforms
from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.gnn_calibration import atomic_torch_save, build_calibration_dataset, set_seed
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified, voc_boxes
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task1_known_iou_quality import model_fingerprint
from tools.owod.diagnostics.run_s_task1_fresh_reference import checked_cohort, fit, pin_json
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


FOLDS = ('visible_even', 'visible_odd')
ROLES = ('fit', 'visible_holdout', 'proxy_holdout')


def inputs_for(plan, output):
    manifest_path = verified(plan['manifest']).resolve()
    manifest = read_json(manifest_path)
    receipt = read_json(verified(plan['sealed_roles']))
    spec = manifest['evaluation']
    mixed_proxy_fold = plan.get('mixed_proxy_fold')
    if ((manifest['schema_version'], manifest['protocol'], spec['ap_mode'], spec['iou_threshold'])
            != (3, 'm-owodb', 'integral', .50) or receipt['state'] != 'complete' or receipt['formal']
            or receipt['manifest_sha256'] != plan['manifest']['sha256']
            or receipt['plan_sha256'] != plan['capacity_plan']['sha256']
            or not receipt['groups_disjoint_by_source_and_sha256'] or receipt['masks'] != plan['masks']
            or receipt.get('mixed_proxy_fold') != mixed_proxy_fold
            or (mixed_proxy_fold is not None and mixed_proxy_fold not in FOLDS)
            or set(receipt['roles']) != {f'{fold}/{role}' for fold in FOLDS for role in ROLES}):
        raise ValueError('Changed schema-3 M protocol or sealed roles')
    root = resolve_image_root(manifest_path, manifest)
    classes = manifest['stages'][0]['classes']
    masks = plan['masks']
    if (set(masks) != set(FOLDS)
            or any(len(mask) != 10 or mask != [category for category in classes if category in mask]
                   for mask in masks.values())
            or set(masks['visible_even']) | set(masks['visible_odd']) != set(classes)):
        raise ValueError('Changed the registered visible and proxy class masks')
    args = Namespace(**read_json(verified(plan['base_args'])))
    budget, endpoints = plan['budget'], plan['endpoints']
    if (args.owod_protocol != 'm-owodb' or args.owod_stage != 0 or args.owod_phase != 'increment'
            or args.owod_known_class_ids != classes or args.owod_current_class_ids != classes
            or args.owod_previous_class_ids or args.owod_manifest_sha256 != plan['manifest']['sha256']
            or not args.owod_discovery or args.discovery_scoring != 'focal' or args.owod_max_detections != 50
            or args.focal_alpha != .25 or args.lr_drop < budget['rounds_per_arm'] or args.sgd
            or args.decoder_bbox_lr_mult != 1. or args.lr_drop_epochs or args.cache_mode
            or any(getattr(args, key) for key in ('pretrained', 'resume', 'frozen_weights', 'graph_gnn_checkpoint',
                                                 'instance_cache', 'owod_screening'))):
        raise ValueError('Changed the native fresh Task 1 args or constant AdamW schedule')
    args.coco_path = args.owod_image_root = str(root)
    args.owod_manifest = str(manifest_path)
    args.backbone_weights = str(verified(plan['backbone']).resolve())
    args.epochs, args.batch_size = budget['rounds_per_arm'], budget['effective_batch']
    args.world_size, args.num_workers, args.distributed = 1, 0, False
    role_sizes = dict(fit=endpoints['fit_images_per_fold'], visible_holdout=endpoints['visible_eval_images_per_fold'],
                      proxy_holdout=endpoints['proxy_eval_images_per_fold'])

    official = set(manifest['splits']['t1_train'])
    seen = set(map(alias, spec['image_source_ids']))
    seen_bytes, cohorts = set(), {}
    for fold in FOLDS:
        visible = plan['masks'][fold]
        payloads, fit_path = {}, None
        for role in ROLES:
            record = receipt['roles'][f'{fold}/{role}']
            path, payload = checked_cohort(record, root, record)
            identities = {alias(source) for source in record['source_ids']}
            fingerprints = set(record['image_sha256'])
            allowed = set(classes) - set(visible) if role == 'proxy_holdout' else set(visible)
            if fold == mixed_proxy_fold and role == 'proxy_holdout':
                by_image = defaultdict(set)
                for ann in payload['annotations']:
                    if ordinary(ann):
                        by_image[ann['image_id']].add(ann['category_id'])
                supported = [by_image[image_id] for image_id in record['image_ids']]
                mixed_count = sum(bool(labels.intersection(visible)) for labels in supported)
                if (any(not labels.intersection(allowed) for labels in supported)
                        or mixed_count != plan['expected_mixed_proxy_images']):
                    raise ValueError(f'Changed ordinary mixed proxy support on {fold}')
                allowed = set(classes)
            if (len(identities) != role_sizes[role]
                    or len(fingerprints) != len(identities) or identities & seen or seen_bytes & fingerprints
                    or not set(record['source_ids']) <= official
                    or {ann['category_id'] for ann in payload['annotations']} != allowed):
                raise ValueError(f'Changed identities or label scope of {fold}/{role}')
            seen.update(identities)
            seen_bytes.update(fingerprints)
            if role == 'fit':
                fit_path = path
            else:
                payloads[role] = payload
        holdout = {key: sorted([row for role in payloads.values() for row in role[key]], key=lambda row: row['id'])
                   for key in ('images', 'annotations', 'categories')}
        if fold == mixed_proxy_fold:
            categories = {row['id']: row for row in payloads['proxy_holdout']['categories']}
            if (categories.keys() != set(classes)
                    or any(categories.get(row['id']) != row for row in payloads['visible_holdout']['categories'])):
                raise ValueError(f'Changed shared category definitions on {fold}')
            holdout['categories'] = [categories[key] for key in sorted(categories)]
        if any(len({row['id'] for row in rows}) != len(rows) for rows in holdout.values()):
            raise ValueError(f'Repeated record in the sealed holdout: {fold}')
        holdout_path = output / fold / 'holdout.json'
        pin_json(holdout_path, holdout)
        evaluation = dict(spec, test_split='sealed_m_task1_masked_released_training_sources', duplicate_test_entries=0,
                          image_source_ids=[row['owod_source_id'] for row in holdout['images']])
        config = Namespace(**{**vars(args), 'seed': plan['seeds'][fold], 'train_ann': str(fit_path),
                            'val_ann': str(holdout_path), 'owod_known_class_ids': visible,
                            'owod_current_class_ids': visible, 'owod_evaluation': evaluation})
        transform = make_coco_transforms('train', lightweight=config.lightweight, no_augmentation=config.no_augmentation,
                                         no_random_crop=config.no_random_crop)
        train = CocoDetection(root, fit_path, transform, return_masks=False, source_objects=True)
        holdout_data = build_calibration_dataset(root, holdout_path, lightweight=config.lightweight)
        if (train.ids != receipt['roles'][f'{fold}/fit']['image_ids']
                or holdout_data.ids != [row['id'] for row in holdout['images']]
                or len(train) != config.batch_size * budget['steps_per_round']):
            raise ValueError(f'Changed ordered loader identities or update budget: {fold}')
        cohorts[fold] = config, train, holdout_data
    return cohorts


@torch.inference_mode()
def evaluate(model, post, args, data, device, output):
    model.eval()
    rows, ordinary, geometry = {}, Counter(), Counter()
    known = args.owod_known_class_ids
    loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
    for step, (samples, targets) in enumerate(loader, 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].view(1, 2).to(device)
        h, w = size[0].tolist()
        raw = model(samples.to(device))
        prediction = post(raw, size)[0]
        rows[image_id] = {key: prediction[key].cpu() for key in ('boxes', 'labels', 'scores')}
        boxes = voc_boxes(box_cxcywh_to_xyxy(raw['pred_boxes'][0]) * size.new_tensor([w, h, w, h]))
        strongest = np.asarray(known)[raw['pred_logits'][0][..., known].argmax(-1).cpu().numpy()]
        for ann in data.coco.imgToAnns[image_id]:
            if any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                continue
            label = ann['category_id']
            ordinary[label] += 1
            if label in known and ((overlaps(np.asarray(ann['voc_bbox']), boxes) > .5) & (strongest == label)).any():
                geometry[label] += 1
        if step == 1 or step % 128 == 0:
            print(f'Terminal evaluation: {step}/{len(data)} images', flush=True)
    metrics = evaluate_author_benchmark(rows, data.coco, known, [], known, args.owod_evaluation,
                                        include_current_stats=True)
    if not metrics['unknown_gt'] or set(ordinary) != set(data.coco.cats):
        raise ValueError('Missing visible or released-proxy ground truth at the fixed endpoint')
    atomic_torch_save(rows, output / 'predictions.pt')
    return dict(metrics=metrics, ordinary_target_counts=dict(ordinary), correct_geometry_counts=dict(geometry),
                correct_geometry_coverage=sum(geometry.values()) / sum(ordinary[label] for label in known))


def paired_result(control, candidate, gate):
    if control['ordinary_target_counts'] != candidate['ordinary_target_counts']:
        raise ValueError('The paired arms scored different target counts')
    base, changed = control['metrics'], candidate['metrics']
    deltas = {key: changed[key] - base[key]
              for key in ('known_ap50', 'u_recall', 'unknown_precision', 'unknown_predictions', 'wi', 'a_ose')}
    deltas['correct_geometry_coverage'] = candidate['correct_geometry_coverage'] - control['correct_geometry_coverage']
    checks = dict(control_known_ap50=base['known_ap50'] >= gate['control_known_ap50_min'],
                  control_proxy_recall=base['u_recall'] > 0,
                  known_ap50=deltas['known_ap50'] >= gate['minimum_known_ap50_gain'],
                  correct_geometry=deltas['correct_geometry_coverage'] >= -gate['maximum_correct_geometry_loss'],
                  released_proxy_recall=deltas['u_recall'] >= -gate['maximum_proxy_recall_loss'],
                  unknown_precision=deltas['unknown_precision'] >= -gate['maximum_unknown_precision_loss'])
    return dict(deltas=deltas, checks=checks, passed=all(checks.values()))


def run(plan, cli, commit, device):
    cohorts = inputs_for(plan, cli.output)
    arm_names = ('control', plan.get('treatment', 'iou_quality'))
    giou_weights = plan.get('final_giou_weights')
    checks, reports = {}, {}
    for fold, (args, train, data) in cohorts.items():
        fold_output = cli.output / fold
        fold_reports = reports[fold] = {}
        common = dict(plan_sha256=cli.plan_sha256, commit=commit, fold=fold)
        for arm in arm_names:
            output = fold_output / arm
            enabled = arm == 'iou_quality'
            config = Namespace(**{**vars(args), 'device': 'cpu', 'output_dir': str(output)})
            recorded_args = dict(vars(config), final_known_iou_quality=enabled)
            if giou_weights is not None:
                recorded_args['final_decoder_giou_weight'] = giou_weights[arm]
            pin_json(output / 'args.json', recorded_args)
            set_seed(config.seed)
            model, loss, posts = build(config)
            post = posts['bbox']
            if (not model.known_ids == loss.known_ids == loss.base.active_class_ids == post.known_ids
                    == config.owod_known_class_ids or loss.base.final_known_iou_quality):
                raise ValueError(f'Changed loss or inference setup: {fold}/{arm}')
            loss.base.final_known_iou_quality = enabled
            if giou_weights is not None:
                if loss.weight_dict['loss_giou'] != giou_weights['control']:
                    raise ValueError('Changed native final decoder GIoU weight')
                loss.weight_dict['loss_giou'] = giou_weights[arm]
            initial = model_fingerprint(model)
            pin_json(fold_output / 'initialization.json', dict(**common, model_sha256=initial))
            identity = dict(**common, arm=arm, initialization_sha256=initial,
                            args_sha256=file_sha256(output / 'args.json'))
            arm_preflight = dict(**identity, fit_images=len(train), holdout_images=len(data), iou_quality=enabled)
            if giou_weights is not None:
                arm_preflight['final_decoder_giou_weight'] = loss.weight_dict['loss_giou']
            if cli.preflight:
                pin_json(output / 'preflight.json', arm_preflight)
                checks[f'{fold}/{arm}'] = arm_preflight
                print(f'Preflight bound {fold}/{arm} to {initial}', flush=True)
                del model, loss, post, posts
                continue
            if read_json(output / 'preflight.json') != arm_preflight:
                raise ValueError(f'Changed CPU-verified inputs: {fold}/{arm}')
            endpoint = output / 'endpoint.json'
            print(f'{fold}/{arm}', flush=True)
            if endpoint.is_file():
                result = read_json(endpoint)
                if result['identity'] != identity:
                    raise ValueError(f'Changed endpoint identity: {fold}/{arm}')
                verified(dict(path=output / result['checkpoint'], sha256=result['checkpoint_sha256']))
            else:
                write_json(cli.output / 'status.json', dict(state='running', fold=fold, arm=arm))
                schedule = dict(max_optimizer_steps_per_fold=plan['budget']['optimizer_steps_per_arm'])
                checkpoint = fit(dict(schedule=schedule), identity, config, model.to(device), loss.to(device),
                                 train, device, output)
                result = dict(identity=identity, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
                              **evaluate(model, post, args, data, device, output))
                write_json(endpoint, result)
            fold_reports[arm] = result
            del model, loss, post, posts
    if cli.preflight:
        pin_json(cli.output / 'preflight.json', dict(state='complete', commit=commit, plan_sha256=cli.plan_sha256,
                                                    model_forwards=0, optimizer_updates=0, arms=checks))
    else:
        panels = {fold: paired_result(*(fold_report[arm] for arm in arm_names), plan['endpoints']['gate'])
                  for fold, fold_report in reports.items()}
        write_json(cli.output / 'comparison.json', dict(state='complete', formal=False, commit=commit,
                   plan_sha256=cli.plan_sha256, panels=panels, arms=reports, released_proxy_only=True,
                   passed=all(row['passed'] for row in panels.values())))
        write_json(cli.output / 'status.json', dict(state='complete'))


def main(*, source_commit=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--cohort-preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    budget = plan['budget']
    if cli.cohort_preflight:
        if (plan['protocol'], plan['task'], plan['formal'], plan['scope']) != (
                'm-owodb', 1, False, 'cohort_preflight_only'):
            raise ValueError('Expected the registered M Task 1 loader preflight')
        cli.output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cli.output / 'run.lock'), timeout=0):
            report = cli.output / 'cohort-preflight.json'
            if report.exists():
                raise FileExistsError(report)
            cohorts = inputs_for(plan, cli.output)
            panels = {fold: dict(fit_images=len(train), holdout_images=len(data),
                                 annotations=len(data.coco.anns), categories=len(data.coco.cats),
                                 holdout_sha256=file_sha256(Path(settings.val_ann)))
                      for fold, (settings, train, data) in cohorts.items()}
            write_json(report, dict(state='complete', formal=False, plan_sha256=cli.plan_sha256,
                                    model_forwards=0, optimizer_updates=0, folds=panels))
        return
    if ((plan['protocol'], plan['task'], plan['formal'], budget['arms'], budget['rounds_per_arm'],
         budget['effective_batch'], budget['optimizer_steps_per_arm']) != ('m-owodb', 1, False, 4, 8, 2, 8192)):
        raise ValueError('Expected the registered four-arm M Task 1 masked diagnostic')
    treatment = plan.get('treatment', 'iou_quality')
    expected_weights = {'control': 2., 'final_giou': 3.} if treatment == 'final_giou' else None
    if treatment not in ('iou_quality', 'final_giou') or plan.get('final_giou_weights') != expected_weights:
        raise ValueError('Changed the registered paired training treatment')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the repository root')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one admitted RTX 3090 by UUID')
    commit = source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if (cli.output / 'comparison.json').exists():
            raise FileExistsError(cli.output / 'comparison.json')
        if not cli.preflight:
            record = read_json(cli.output / 'preflight.json')
            if record['commit'] != commit or record['plan_sha256'] != cli.plan_sha256:
                raise ValueError('Run the CPU preflight for this commit and plan before fitting')
        run(plan, cli, commit, torch.device('cpu' if cli.preflight else 'cuda:0'))


if __name__ == '__main__':
    main()
