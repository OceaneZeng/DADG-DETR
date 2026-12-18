"""Replay the archived matched M Task 1 pair with the locked unknown selector."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
import torch

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset, set_seed
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.screening_data import subset, write_json


FOLDS = ('visible_even', 'visible_odd')
ARMS = ('control', 'iou_quality')
METRICS = ('current_ap50', 'known_ap50', 'u_recall', 'unknown_precision', 'unknown_predictions', 'unknown_gt',
           'wi', 'a_ose', 'h_score')


def seal_panels(plan, manifest, paths, image_root, output):
    release = read_json(paths['increment_train'])
    author = read_json(paths['full_val'])['images']
    images = {row['id']: row for row in release['images']}
    classes = manifest['stages'][0]['classes']
    labels = defaultdict(Counter)
    for ann in release['annotations']:
        if ordinary(ann):
            labels[ann['image_id']][ann['category_id']] += 1
    blocked = {alias(row['owod_source_id']) for row in author}
    unrelated_fit_sources = set()

    def add_roles(roles, separate_fit_roles):
        if any(name not in roles or not name.endswith('/fit') for name in separate_fit_roles):
            raise ValueError('Only explicitly identified unrelated fit roles can enter the alternate pool')
        for name, sources in roles.items():
            destination = unrelated_fit_sources if name in separate_fit_roles else blocked
            destination.update(map(alias, sources))

    for pin in plan['score_history']:
        history = read_json(verified(pin))
        add_roles(history['source_ids_by_role'], pin.get('allow_unrelated_fit_roles', ()))
    for pin in plan['excluded_role_seals']:
        seal = read_json(verified(pin))
        add_roles({name: role['source_ids'] for name, role in seal['roles'].items()},
                  pin.get('allow_unrelated_fit_roles', ()))
    for fit in plan['fit'].values():
        blocked.update(alias(row['owod_source_id']) for row in read_json(verified(fit))['images'])
    author_and_train = [*author, *images.values()]
    blocked_bytes = {file_sha256(image_root / row['file_name']) for row in author_and_train
                     if alias(row['owod_source_id']) in blocked}
    unrelated_fit_bytes = {file_sha256(image_root / row['file_name']) for row in images.values()
                           if alias(row['owod_source_id']) in unrelated_fit_sources - blocked}
    candidates, seen_bytes, seen_sources = [], set(), set()
    seed = plan['seed']
    order = sorted(labels, key=lambda image_id: sha256(f'{seed}:{images[image_id]["owod_source_id"]}'.encode()).digest())
    for image_id in order:
        row = images[image_id]
        source = alias(row['owod_source_id'])
        if source in blocked or source in seen_sources:
            continue
        digest = file_sha256(image_root / row['file_name'])
        if digest not in blocked_bytes and digest not in seen_bytes:
            candidates.append((row, digest))
            seen_sources.add(source)
            seen_bytes.add(digest)

    size = plan['images_per_fold']
    min_images = plan['min_class_images']
    min_instances = plan['min_class_instances']
    min_mixed = plan['min_mixed_images']
    count = len(candidates)
    if count < 2 * size:
        raise ValueError(f'Only {count} byte- and source-disjoint candidates for {2 * size} panel slots')
    # Each image goes into at most one fold. Both panels retain all released classes.
    stride = 2 * len(classes) + 2
    constraints = lil_matrix((count + 2 * stride, 2 * count))
    lower = [0] * count + [size, *([min_images] * len(classes)), *([min_instances] * len(classes)), min_mixed] * 2
    upper = np.r_[[1] * count, [size, *([np.inf] * (stride - 1))] * 2]
    priorities = np.random.default_rng(seed).uniform(size=2 * count)
    for fold_index, fold in enumerate(FOLDS):
        offset = count + fold_index * stride
        visible = set(plan['masks'][fold])
        for i, (row, _) in enumerate(candidates):
            col = i + fold_index * count
            cats = labels[row['id']]
            constraints[i, col] = constraints[offset, col] = 1
            for j, category in enumerate(classes, 1):
                constraints[offset + j, col] = category in cats
                constraints[offset + len(classes) + j, col] = cats[category]
            constraints[offset + stride - 1, col] = bool(cats.keys() & visible and cats.keys() - visible)
    solution = milp(priorities, integrality=np.ones(2 * count), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(constraints.tocsr(), lower, upper),
                    options={'time_limit': 30, 'mip_rel_gap': .02})
    if solution.x is None:
        support = Counter(category for row, _ in candidates for category in labels[row['id']])
        instances = Counter()
        for row, _ in candidates:
            instances.update(labels[row['id']])
        raise ValueError(f'Cannot seal both panels: {solution.message}. Eligible images={count}; '
                         f'class images={dict(support)}; class instances={dict(instances)}')

    panels, used = {}, set()
    for fold_index, fold in enumerate(FOLDS):
        selected = [entry for entry, x in zip(candidates, solution.x[fold_index * count:(fold_index + 1) * count])
                    if x > .5]
        source_bytes = {row['owod_source_id']: digest for row, digest in selected}
        visible = set(plan['masks'][fold])
        support = Counter(category for row, _ in selected for category in labels[row['id']])
        instances = Counter()
        mixed = 0
        for row, _ in selected:
            cats = labels[row['id']]
            instances.update(cats)
            mixed += bool(cats.keys() & visible and cats.keys() - visible)
        if (len(source_bytes) != size or used & source_bytes.keys() or mixed < min_mixed
                or any(support[category] < min_images or instances[category] < min_instances for category in classes)):
            raise ValueError(f'Allocation violates the registered support on {fold}')
        used.update(source_bytes)
        path = output / f'{fold}.json'
        write_json(path, subset(release, source_bytes, set(classes)))
        reused = sum(alias(source) in unrelated_fit_sources or digest in unrelated_fit_bytes
                     for source, digest in source_bytes.items())
        panels[fold] = dict(annotation=dict(path=str(path.resolve()), sha256=file_sha256(path)),
                            source_bytes=source_bytes, mixed_images=mixed, ordinary_images=dict(support),
                            ordinary_instances=dict(instances), unrelated_fit_exposed_images=reused)
    return panels, count


def checked_arm_state(plan, fold, arm):
    entry = plan['participants'][fold][arm]
    args = Namespace(**read_json(verified(entry['args'])))
    endpoint = read_json(verified(entry['endpoint']))
    checkpoint = verified(entry['checkpoint'])
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    identity = endpoint['identity']
    backed_by = verified(plan['backbone']).resolve()
    if (identity != saved['identity'] or identity['fold'] != fold or identity['arm'] != arm
            or identity['commit'] != plan['training_commit'] or identity['args_sha256'] != entry['args']['sha256']
            or endpoint['checkpoint_sha256'] != entry['checkpoint']['sha256']
            or Path(args.train_ann).resolve() != verified(plan['fit'][fold]).resolve()
            or not saved['diagnostic_only'] or saved['rounds_done'] != 8
            or int(saved['ema']['ema_update_count']) != 8192
            or not (args.owod_known_class_ids == args.owod_current_class_ids == plan['masks'][fold])
            or args.owod_previous_class_ids or args.owod_max_detections != 50 or args.discovery_scoring != 'focal'
            or args.owod_manifest_sha256 != plan['manifest']['sha256']
            or Path(args.backbone_weights).resolve() != backed_by
            or bool(args.final_known_iou_quality) != (arm == 'iou_quality')):
        raise ValueError(f'Unexpected training or model identity for {fold}/{arm}')
    return args, saved, backed_by


def arm_inputs(plan, fold, arm, root):
    args, saved, backed_by = checked_arm_state(plan, fold, arm)
    args.device, args.coco_path, args.backbone_weights = 'cpu', str(root), str(backed_by)
    set_seed(args.seed)
    model, _, processors = build(args)
    model.load_state_dict(saved['model'], strict=True)
    post = processors['bbox']
    if post.known_ids != plan['masks'][fold] or post.max_detections != 50 or post.scoring != 'focal':
        raise ValueError(f'Changed focal Top-50 for {fold}/{arm}')
    return model.eval(), post, args


def run(plan, cli, source_commit):
    manifest_path = verified(plan['manifest']).resolve()
    manifest, paths = stage_files(manifest_path, 0)
    extension = Path(MSDA.__file__).resolve()
    locked = read_json(verified(plan['locked_parent']))
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or locked['locked_inference_rule'] != 'native_representative_refill'
            or source_commit != plan['source_commit'] or extension.parent != Path.cwd()
            or file_sha256(extension) != plan['extension_sha256'] or set(plan['masks']) != set(FOLDS)):
        raise ValueError('Use the pinned M-OWODB data, inference rule, source and sm_86 extension')
    root = resolve_image_root(manifest_path, manifest)
    report = dict(state='complete', protocol='m-owodb', task=1, formal=False, proxy_only=True,
                  commit=source_commit, plan_sha256=cli.plan_sha256, optimizer_updates=0, model_forwards=0)
    if cli.preflight_record:
        preflight = read_json(verified(dict(path=cli.preflight_record, sha256=cli.preflight_sha256)))
        if (preflight['commit'], preflight['plan_sha256'], preflight['model_forwards']) != (source_commit, cli.plan_sha256, 0):
            raise ValueError('Mismatched fixed preflight')
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one admitted RTX 3090 by UUID')
        device = torch.device('cuda:0')
        panels = preflight['panels']
    else:
        panels, report['eligible_sources'] = seal_panels(plan, manifest, paths, root, cli.output)
    report['panels'] = panels
    report['scores'] = scores = {}
    for fold, panel in panels.items():
        path = verified(panel['annotation'])
        rows = read_json(path)['images']
        actual = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in rows}
        if actual != panel['source_bytes'] or len(rows) != plan['images_per_fold']:
            raise ValueError(f'Changed sealed image bytes on {fold}')
        visible = plan['masks'][fold]
        scores[fold] = {}
        for arm in ARMS:
            model, post, args = arm_inputs(plan, fold, arm, root)
            data = build_calibration_dataset(root, path, lightweight=args.lightweight)
            if len(data) != plan['images_per_fold']:
                raise ValueError(f'Changed loader size on {fold}')
            if cli.preflight_record:
                fold_arm = f'{fold}/{arm}'
                entry = dict(source_ids=[row['owod_source_id'] for row in rows], mixed_images=panel['mixed_images'])
                result = score_fold(fold_arm.replace('/', '-'), model.to(device), post, data, entry,
                                    visible, manifest['evaluation'], device, dict(gate=plan['refill_gate']),
                                    select_native_representative_refill, cli.output,
                                    test_split='sealed_m_task1_iou_quality_refill')
                scores[fold][arm] = {name: {key: metrics[key] for key in METRICS}
                                     for name, metrics in result['metrics'].items()}
                report['model_forwards'] += len(data)
            print(f'Validated {fold}/{arm}', flush=True)
            del model
    if cli.preflight_record:
        if report['model_forwards'] != 4 * plan['images_per_fold']:
            raise ValueError('Changed forward budget')
        report['deltas'] = deltas = {}
        for fold, pairs in scores.items():
            base, combined = (pairs[arm]['candidate'] for arm in ARMS)
            deltas[fold] = {key: combined[key] - base[key] for key in METRICS}
        report['passed'] = all(row['known_ap50'] >= plan['min_known_ap50_gain'] and row['u_recall'] >= 0
                               for row in deltas.values())
        report['preflight_sha256'] = cli.preflight_sha256
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--preflight-record', type=Path)
    parser.add_argument('--preflight-sha256')
    cli = parser.parse_args()
    if bool(cli.preflight_record) != bool(cli.preflight_sha256):
        parser.error('Replay requires the fixed preflight record and its digest')
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    cli.output.mkdir(parents=True, exist_ok=True)
    name = 'preflight.json' if cli.preflight else 'comparison.json'
    path = cli.output / name
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        write_json(path, run(plan, cli, os.environ['TREE_DETR_DIAGNOSTIC_SHA']))


if __name__ == '__main__':
    main()
