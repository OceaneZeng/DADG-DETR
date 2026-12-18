"""Run the sealed M Task 1 native-focal versus matched-positive IoU pair."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from hashlib import sha256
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
from tools.owod.diagnostics.probe_formal_top50_coverage import verified, voc_boxes
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_s_task1_fresh_reference import checked_cohort, fit, pin_json
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


ARMS = ('control', 'iou_quality')
PANELS = ('panel-a', 'panel-b')


def inputs_for(plan):
    inputs = plan['inputs']
    manifest_path = verified(inputs['manifest']).resolve()
    manifest = read_json(manifest_path)
    receipt = read_json(verified(inputs['materialization']))
    if (manifest['schema_version'], manifest['protocol'], receipt['state'], receipt['formal'],
            receipt['manifest_sha256'], receipt['plan_sha256'], receipt['final_independent_qualification']) != (
            3, 'm-owodb', 'complete', False, inputs['manifest']['sha256'], plan['roster_plan_sha256'], False):
        raise ValueError('Changed M Task 1 source roles')
    root = resolve_image_root(manifest_path, manifest)
    known = manifest['stages'][0]['classes']
    fit_home = receipt['roles']['fit']
    sizes = [plan['schedule']['fit_images'], *([plan['schedule']['panel_images']] * len(PANELS))]
    cohorts = {}
    seen = set(manifest['evaluation']['image_source_ids'])
    image_hashes = set()
    for role, size in zip(('fit', *PANELS), sizes, strict=True):
        record = receipt['roles'][role]
        path, payload = checked_cohort(record, root, record)
        sources, hashes = set(record['source_ids']), set(record['image_sha256'])
        if (len(sources) != size or len(hashes) != size or seen & sources or image_hashes & hashes
                or {ann['category_id'] for ann in payload['annotations']} != set(known)):
            raise ValueError(f'Invalid sealed M role: {role}')
        seen.update(sources)
        image_hashes.update(hashes)
        cohorts[role] = path, record

    args = Namespace(**read_json(verified(inputs['args'])))
    budget = plan['schedule']
    if (args.owod_protocol != 'm-owodb' or args.owod_stage != 0 or args.owod_phase != 'increment'
            or args.owod_known_class_ids != known or args.owod_current_class_ids != known
            or args.owod_previous_class_ids or args.owod_manifest_sha256 != inputs['manifest']['sha256']
            or not args.owod_discovery or args.discovery_scoring != 'focal' or args.owod_max_detections != 50
            or args.focal_alpha != .25 or args.seed != budget['seed'] or args.lr_drop < budget['epochs']
            or args.sgd or args.decoder_bbox_lr_mult != 1. or args.lr_drop_epochs or args.cache_mode
            or any(getattr(args, key) for key in ('pretrained', 'resume', 'frozen_weights', 'graph_gnn_checkpoint',
                                                'instance_cache', 'owod_screening'))):
        raise ValueError('Expected the native fresh Task 1 initialization and constant AdamW schedule')
    args.train_ann = str(cohorts['fit'][0])
    args.val_ann = None
    args.coco_path = args.owod_image_root = str(root)
    args.owod_manifest = str(manifest_path)
    args.owod_evaluation = None
    args.backbone_weights = str(verified(inputs['backbone']).resolve())
    args.epochs, args.batch_size = budget['epochs'], budget['batch_size']
    args.world_size, args.num_workers, args.distributed = 1, 0, False
    transform = make_coco_transforms('train', lightweight=args.lightweight, no_augmentation=args.no_augmentation,
                                     no_random_crop=args.no_random_crop)
    train = CocoDetection(root, args.train_ann, transform, return_masks=False, source_objects=True)
    if train.ids != fit_home['image_ids']:
        raise ValueError('Training loader changed the sealed image ordering')
    return args, train, {name: cohorts[name] for name in PANELS}, manifest['evaluation']


def model_fingerprint(model):
    digest = sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate_panel(model, post, args, name, panel, specification, device, output):
    path, record = panel
    data = build_calibration_dataset(Path(args.coco_path), path, lightweight=args.lightweight)
    if data.ids != record['image_ids']:
        raise ValueError(f'Changed terminal panel order: {name}')
    spec = dict(specification, test_split='m_task1_sealed_training_source', duplicate_test_entries=0,
                image_source_ids=record['source_ids'])
    rows, outcomes = {}, {}
    coverage, occupancy = Counter(), Counter()
    loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
    known = args.owod_known_class_ids
    for step, (samples, targets) in enumerate(loader, 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].view(1, 2).to(device)
        h, w = size[0].tolist()
        raw = model(samples.to(device))
        boxes = voc_boxes(box_cxcywh_to_xyxy(raw['pred_boxes'][0]) * size.new_tensor([w, h, w, h]))
        logits = raw['pred_logits'][0][..., known]
        strongest = np.asarray(known)[logits.argmax(-1).cpu().numpy()]
        row = post(raw, size, include_top_indices=True)[0]
        row = {key: row[key].cpu() for key in ('boxes', 'labels', 'scores', 'top_indices')}
        rows[image_id] = row
        emitted_boxes, emitted_labels = voc_boxes(row['boxes']), row['labels'].numpy()
        scores = np.asarray([float(f'{score:.3f}') for score in row['scores'].tolist()])
        unique_queries = len(set((row['top_indices'] // (len(known) + 1)).tolist()))
        occupancy.update(known_rows=int((emitted_labels != 91).sum()), unknown_rows=int((emitted_labels == 91).sum()),
                         repeated_query_rows=len(emitted_labels) - unique_queries)
        for ann in data.coco.imgToAnns[image_id]:
            if any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                continue
            truth, label = np.asarray(ann['voc_bbox']), ann['category_id']
            geometry = overlaps(truth, boxes) > .5
            same_class = emitted_labels == label
            overlap = overlaps(truth, emitted_boxes)
            valid = same_class & (overlap > .5)
            partial = same_class & (overlap >= .1) & (overlap <= .5)
            correct_geometry = bool((geometry & (strongest == label)).any())
            partial_ahead = bool(valid.any() and partial.any() and scores[partial].max() > scores[valid].max())
            coverage.update(objects=1, geometry=int(geometry.any()), correct_geometry=int(correct_geometry),
                            typed_top50=int(valid.any()), partial_ahead=int(partial_ahead))
            outcomes[ann['id']] = dict(category=label, correct_geometry=correct_geometry,
                                       typed_top50=bool(valid.any()), partial_ahead=partial_ahead)
        if step == 1 or step % 128 == 0:
            print(f'Evaluating {name}: {step}/{len(data)}', flush=True)
    metrics = evaluate_author_benchmark(rows, data.coco, known, [], known, spec,
                                        include_current_stats=True, include_matched_ids=True)
    matched = {ann_id for ids in metrics.pop('matched_annotation_ids').values() for ann_id in ids}
    for name_unavailable in ('u_recall', 'unknown_precision', 'wi', 'a_ose', 'h_score'):
        metrics[name_unavailable] = None  # Only released-class annotations are in these panels.
    for ann_id, result in outcomes.items():
        result['voc_tp'] = ann_id in matched
    atomic_torch_save(rows, output / f'{name}-predictions.pt')
    write_json(output / f'{name}-objects.json', outcomes)
    return dict(metrics=metrics, coverage=dict(coverage), occupancy=dict(occupancy))


def compare(plan, arms, output):
    panels = {}
    for name in PANELS:
        control, candidate = (arms[arm]['panels'][name] for arm in ARMS)
        base, changed = control['coverage'], candidate['coverage']
        if base['objects'] != changed['objects']:
            raise ValueError('Paired arms have different evaluation annotations')
        ap_change = candidate['metrics']['known_ap50'] - control['metrics']['known_ap50']
        geometry_change = (changed['correct_geometry'] - base['correct_geometry']) / base['objects']
        before, after = (read_json(output / arm / f'{name}-objects.json') for arm in ARMS)
        if before.keys() != after.keys():
            raise ValueError('Paired arms have different per-target identities')
        turnover = {}
        for key in ('voc_tp', 'partial_ahead', 'correct_geometry', 'typed_top50'):
            positive = [{ann for ann, result in arm.items() if result[key]} for arm in (before, after)]
            turnover[key] = dict(gained=len(positive[1] - positive[0]), lost=len(positive[0] - positive[1]))
        gate = plan['gate']
        panels[name] = dict(known_ap50_change=ap_change, correct_geometry_change=geometry_change, turnover=turnover,
                            passed=ap_change >= gate['known_ap50_gain'] and
                            geometry_change >= -gate['correct_geometry_max_loss'])
    return panels


def main(*, source_commit=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--reuse-control-commit')
    parser.add_argument('--reuse-control-endpoint-sha256')
    cli = parser.parse_args()
    if bool(cli.reuse_control_commit) != bool(cli.reuse_control_endpoint_sha256):
        parser.error('Reusing a completed control requires its source commit and endpoint digest')
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 1, False):
        raise ValueError('Expected the registered M Task 1 classification diagnostic')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['inputs']['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the repository root')
    device = torch.device('cpu' if cli.preflight else 'cuda:0')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified idle RTX 3090 by UUID')
    commit = source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    control_commit = cli.reuse_control_commit or commit
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if (cli.output / 'comparison.json').exists():
            raise FileExistsError(cli.output / 'comparison.json')
        args, train, panels, spec = inputs_for(plan)
        common = dict(plan_sha256=cli.plan_sha256, commit=commit)
        if cli.reuse_control_commit:
            verified(dict(path=cli.output / 'control' / 'endpoint.json', sha256=cli.reuse_control_endpoint_sha256))
        reports, initial = {}, {}
        for arm in ARMS:
            arm_dir = cli.output / arm
            config = Namespace(**{**vars(args), 'device': 'cpu', 'output_dir': str(arm_dir)})
            pin_json(arm_dir / 'args.json', dict(vars(config), final_known_iou_quality=arm == 'iou_quality'))
            set_seed(args.seed)
            model, criterion, posts = build(config)
            criterion.base.final_known_iou_quality = arm == 'iou_quality'
            post = posts['bbox']
            if not model.known_ids == criterion.known_ids == criterion.base.active_class_ids == post.known_ids:
                raise ValueError('Discovery and classification use different released classes')
            initial[arm] = model_fingerprint(model)
            pin_json(cli.output / 'initialization.json', dict(plan_sha256=cli.plan_sha256, commit=control_commit,
                                                             model_sha256=initial[arm]))
            if cli.preflight:
                continue
            arm_commit = control_commit if arm == 'control' else commit
            identity = dict(plan_sha256=cli.plan_sha256, commit=arm_commit,
                            arm=arm, args_sha256=file_sha256(arm_dir / 'args.json'),
                            initialization_sha256=initial[arm])
            endpoint = arm_dir / 'endpoint.json'
            if endpoint.is_file():
                report = read_json(endpoint)
                if report['identity'] != identity:
                    raise ValueError(f'Changed paired run: {arm}')
                verified(dict(path=arm_dir / report['checkpoint'], sha256=report['checkpoint_sha256']))
            else:
                write_json(cli.output / 'status.json', dict(state='running', arm=arm))
                schedule = dict(max_optimizer_steps_per_fold=plan['schedule']['steps_per_arm'])
                checkpoint = fit(dict(schedule=schedule), identity, config, model.to(device), criterion.to(device),
                                 train, device, arm_dir)
                model.eval()
                observations = {name: evaluate_panel(model, post, args, name, panel, spec, device, arm_dir)
                                for name, panel in panels.items()}
                report = dict(identity=identity, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
                              panels=observations)
                write_json(endpoint, report)
            reports[arm] = report
            del model, criterion, post, posts
        if cli.preflight:
            pin_json(cli.output / 'preflight.json', dict(**common, fit_images=len(train), initial=initial))
            return
        results = compare(plan, reports, cli.output)
        write_json(cli.output / 'comparison.json', dict(**common, state='complete', formal=False,
                   passed=all(row['passed'] for row in results.values()), arms=reports, panels=results,
                   unknown_labels_available=False, final_independent_qualification=False))
        write_json(cli.output / 'status.json', dict(state='complete'))


if __name__ == '__main__':
    main()
