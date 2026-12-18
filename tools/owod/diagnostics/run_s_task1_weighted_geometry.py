"""Run one arm of the registered S Task 1 category-weighted geometry pair."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
import os
from pathlib import Path
from statistics import mean

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from datasets.coco import CocoDetection, make_coco_transforms
from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.analysis.s_task1_dense_capacity import box_size
from tools.analysis.s_task1_weighted_geometry_preflight import ordinary
from tools.owod.gnn_calibration import build_calibration_dataset, set_seed
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_s_task1_fresh_reference import checked_cohort, fit, pin_json
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_s_task1_proxy_geometry import dense_target_trace
from util.misc import collate_fn


FOLDS = ('visible_even', 'visible_odd')
ARMS = ('control', 'category_weighted')


def setup(plan, roster_spec, fold, arm, output):
    budget = plan['budget']
    manifest_path = verified(plan['manifest'])
    manifest = checked(**plan['manifest'])
    if (manifest['schema_version'], manifest['protocol'], manifest['evaluation']['ap_mode'],
            manifest['evaluation']['iou_threshold']) != (3, 's-owodb', 'voc2007_11point', .50):
        raise ValueError('Changed S author evaluation')
    root = resolve_image_root(manifest_path.resolve(), manifest)
    fit_receipt = checked(**plan['fit_roster'])
    rosters = checked(roster_spec, fit_receipt['plan_sha256'])
    material = checked(**plan['materialization'])
    if (fit_receipt['state'] != 'complete' or material['state'] != 'complete' or material['formal']
            or not material['content_disjoint'] or material['plan_sha256'] != plan['design']['sha256']
            or rosters['inputs']['manifest'] != plan['manifest']):
        raise ValueError('Changed fit or evaluation binding')
    roster = rosters['folds'][fold]
    fit_path, fit_data = checked_cohort(fit_receipt['folds'][f'{fold}/fit'], root, roster['fit'])
    holdout = material['folds'][f'{fold}/holdout']
    holdout_path, _ = checked_cohort(holdout, root, holdout)
    full_fit_sources = {source for key in FOLDS for source in rosters['folds'][key]['fit']['source_ids']}
    full_fit_bytes = {digest for key in FOLDS for digest in fit_receipt['folds'][f'{key}/fit']['image_sha256']}
    if full_fit_sources.intersection(holdout['source_ids']) or full_fit_bytes.intersection(holdout['image_sha256']):
        raise ValueError('A sealed evaluation source or content appears in the fit')
    visible, proxy = set(roster['visible']), set(roster['masked_proxy'])
    if (visible & proxy or visible | proxy != set(manifest['stages'][0]['classes'])
            or {ann['category_id'] for ann in fit_data['annotations']} != visible):
        raise ValueError('Changed visible and masked class roles')
    fit_spec = material['fit'][fold]
    counts = Counter(str(ann['category_id']) for ann in fit_data['annotations'] if ordinary(ann))
    weights = fit_spec['weights']
    mean_weight = sum(count * weights[category] for category, count in counts.items()) / sum(counts.values())
    if (dict(counts) != fit_spec['ordinary_annotations'] or fit_spec['fit_sha256'] != file_sha256(fit_path)
            or weights.keys() != counts.keys() or not isclose(mean_weight, 1., rel_tol=0., abs_tol=1e-12)):
        raise ValueError('Changed fit-only category weighting receipt')
    args = Namespace(**checked(**plan['base_args'][fold]))
    if (args.owod_protocol != 's-owodb' or args.owod_stage != 0 or args.owod_phase != 'increment'
            or args.owod_known_class_ids != roster['visible'] or args.owod_current_class_ids != roster['visible']
            or args.owod_previous_class_ids or args.discovery_scoring != 'focal' or args.owod_max_detections != 50
            or args.discovery_warmup != 1 or args.discovery_pseudo_epoch_offset != 0
            or args.seed != plan['seeds'][fold] or any(getattr(args, key) for key in (
                'pretrained', 'resume', 'frozen_weights', 'graph_gnn_checkpoint', 'instance_cache'))):
        raise ValueError('Changed native masked-class baseline arguments')
    args.train_ann, args.val_ann = str(fit_path), str(holdout_path)
    args.coco_path = args.owod_image_root = str(root)
    args.output_dir = str(output)
    args.owod_evaluation = dict(manifest['evaluation'], test_split='sealed_s_task1_weighted_geometry',
                                duplicate_test_entries=0, image_source_ids=holdout['source_ids'])
    args.owod_manifest = str(manifest_path.resolve())
    args.backbone_weights = str(verified(plan['backbone']))
    args.epochs, args.batch_size = budget['rounds_per_arm'], budget['effective_batch']
    args.world_size, args.num_workers, args.distributed = 1, 0, False
    args.screen_geometry_category_weights = weights if arm == ARMS[1] else None
    pin_json(output / 'args.json', vars(args))
    train = CocoDetection(root, fit_path, make_coco_transforms('train', lightweight=True),
                          return_masks=False, source_objects=True)
    data = build_calibration_dataset(root, holdout_path, lightweight=True)
    if train.ids != roster['fit']['image_ids'] or len(train) != budget['fit_images_per_fold']:
        raise ValueError('Changed train ordering or budget')
    if len(data) != plan['endpoints']['eval_images_per_fold'] or set(data.ids) != set(holdout['image_ids']):
        raise ValueError('Changed held-out image identities or budget')
    role = material['prospective_roles'][f'{fold}/proxy_holdout']
    strata = {(row['category'], row['size']): row['targets'] for row in role['reportable_strata']}
    primary = {key for key in strata if key[0] != 1}
    registered = plan['endpoints']['primary_strata'][fold]
    if len(primary) != registered['strata'] or sorted({key[0] for key in primary}) != registered['categories']:
        raise ValueError('Changed predeclared proxy strata')
    return args, train, data, strata


def initial_state_sha256(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(f'{name} {tuple(tensor.shape)} {tensor.dtype}\n'.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def macro(rows, field):
    by_category = defaultdict(list)
    for entry in rows:
        if entry['category'] != 1:
            by_category[entry['category']].append(entry[field] / entry['targets'])
    return mean(mean(values) for values in by_category.values())


@torch.inference_mode()
def score(model, post, data, args, device, strata):
    model.eval()
    predictions, target_rows = {}, {}
    selector = model.detr.transformer.instance_proposals
    known = set(args.owod_known_class_ids)
    for step, (samples, items) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target, = items
        image_id = int(target['image_id'])
        size = target['orig_size'].view(1, 2).to(device)
        height, width = size[0].tolist()
        outputs = model(samples.to(device))
        detection = post(outputs, size)[0]
        predictions[image_id] = {key: detection[key].cpu() for key in ('boxes', 'labels', 'scores')}
        annotations = [ann for ann in data.coco.imgToAnns[image_id]
                       if ann['category_id'] not in known and ordinary(ann)]
        if annotations:
            scale = outputs['pred_boxes'].new_tensor([width, height, width, height])
            trace = dense_target_trace(annotations, outputs['geometry'], selector, scale)
            for annotation in annotations:
                key = annotation['id']
                target_rows[key] = dict(category=annotation['category_id'], size=box_size(annotation),
                                        dense=trace[key]['dense'] > .50)
        if step == 1 or step % 128 == 0 or step == len(data):
            print(f'Terminal evaluation {step}/{len(data)} images', flush=True)
    if set(predictions) != set(data.ids):
        raise ValueError('Terminal evaluation is incomplete')
    metrics = evaluate_author_benchmark(predictions, data.coco, args.owod_known_class_ids, [],
                                        args.owod_known_class_ids, args.owod_evaluation, include_matched_ids=True)
    matched = set(metrics.pop('matched_annotation_ids')[-1])
    counts, dense, typed = Counter(), Counter(), Counter()
    for key, row in target_rows.items():
        stratum = row['category'], row['size']
        counts[stratum] += 1
        dense[stratum] += row['dense']
        row['typed_top50'] = key in matched
        typed[stratum] += row['typed_top50']
    if any(counts[key] != expected for key, expected in strata.items()):
        raise ValueError('Changed predeclared target counts')
    summaries = [dict(category=key[0], size=key[1], targets=count, dense=dense[key], typed_top50=typed[key])
                 for key, count in sorted(strata.items())]
    return dict(metrics=metrics, strata=summaries, targets=target_rows, model_forwards=len(predictions),
                dense_macro=macro(summaries, 'dense'), proxy_top50_macro=macro(summaries, 'typed_top50'))


def summarize(plan, cli):
    gate = plan['endpoints']['gate']
    results, updates, forwards = {}, 0, 0
    for fold in FOLDS:
        reports, refs = [], {}
        for arm in ARMS:
            path = cli.output / fold / arm / 'endpoint.json'
            report = read_json(path)
            if (report['state'], report['formal'], report['plan_sha256'], report['commit'],
                    report['fold'], report['arm'], report['optimizer_updates'], report['model_forwards']) != (
                    'complete', False, cli.plan_sha256, cli.commit, fold, arm, plan['budget']['updates_per_arm'],
                    plan['endpoints']['eval_images_per_fold']):
                raise ValueError(f'Changed paired endpoint: {fold}/{arm}')
            if file_sha256(path.parent / report['checkpoint']) != report['checkpoint_sha256']:
                raise ValueError(f'Changed terminal checkpoint: {fold}/{arm}')
            reports.append(report)
            refs[arm] = dict(path=str(path), sha256=file_sha256(path), metrics=report['metrics'],
                             dense_macro=report['dense_macro'], proxy_top50_macro=report['proxy_top50_macro'])
            updates += report['optimizer_updates']
            forwards += report['model_forwards']
        control, candidate = reports
        if (control['initial_state_sha256'] != candidate['initial_state_sha256']
                or control['targets'].keys() != candidate['targets'].keys()
                or any((row['category'], row['size']) != (
                    candidate['targets'][key]['category'], candidate['targets'][key]['size'])
                    for key, row in control['targets'].items())):
            raise ValueError(f'Changed paired target identities or initialization: {fold}')
        dense_gain = candidate['dense_macro'] - control['dense_macro']
        proxy_gain = candidate['proxy_top50_macro'] - control['proxy_top50_macro']
        ap_gain = candidate['metrics']['known_ap50'] - control['metrics']['known_ap50']
        passed = (dense_gain >= gate['minimum_dense_coverage_gain']
                  and proxy_gain >= gate['minimum_proxy_top50_macro_recall_gain']
                  and ap_gain >= -gate['maximum_visible_known_ap50_loss'])
        results[fold] = dict(arms=refs, dense_macro_gain=dense_gain, proxy_top50_macro_gain=proxy_gain,
                             visible_known_ap50_gain=ap_gain, gate_passed=passed)
    if (updates, forwards) != (plan['budget']['maximum_total_updates'],
                               plan['budget']['maximum_terminal_image_forwards']):
        raise ValueError('Unexpected total paired budget')
    pin_json(cli.output / 'comparison.json', dict(
        state='complete', formal=False, plan_sha256=cli.plan_sha256, commit=cli.commit, optimizer_updates=updates,
        detector_forwards=forwards, folds=results, gate_passed=all(report['gate_passed'] for report in results.values())))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--roster-spec', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--fold', choices=FOLDS)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--commit', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    cli = parser.parse_args()
    plan = checked(cli.plan, cli.plan_sha256)
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], budget['rounds_per_arm'], budget['effective_batch'],
         budget['updates_per_arm'], budget['arms']) != ('s-owodb', 1, False, 4, 2, 24576, 4)
            or len(cli.commit) != 40):
        raise ValueError('Expected the registered S Task 1 pair plan')
    if cli.summarize:
        summarize(plan, cli)
        return
    if not all((cli.roster_spec, cli.fold, cli.arm)):
        parser.error('Each individual arm requires the fit roster, fold and arm')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the repository root')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one admitted RTX 3090 by UUID')
    device = torch.device('cpu' if cli.preflight else 'cuda:0')
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        destination = cli.output / 'endpoint.json'
        if destination.exists():
            raise FileExistsError(destination)
        args, train, data, strata = setup(plan, cli.roster_spec, cli.fold, cli.arm, cli.output)
        set_seed(args.seed)
        model, criterion, posts = build(Namespace(**{**vars(args), 'device': str(device)}))
        known = args.owod_known_class_ids
        post = posts['bbox']
        if not model.known_ids == criterion.known_ids == criterion.base.active_class_ids == post.known_ids == known:
            raise ValueError('Model, loss or readout changed the sealed class mask')
        identity = dict(plan_sha256=cli.plan_sha256, fold=cli.fold, arm=cli.arm,
                        args_sha256=file_sha256(cli.output / 'args.json'), initial_state_sha256=initial_state_sha256(model),
                        commit=cli.commit)
        preflight = cli.output / 'preflight.json'
        if cli.preflight:
            pin_json(preflight, dict(**identity, fit=len(train), holdout=len(data)))
            print(f'Preflight bound {cli.fold}/{cli.arm} to {identity["initial_state_sha256"]}', flush=True)
            return
        if read_json(preflight) != dict(**identity, fit=len(train), holdout=len(data)):
            raise ValueError('Starting state does not match the recorded paired preflight')
        counterpart = ARMS[1] if cli.arm == ARMS[0] else ARMS[0]
        peer = cli.output.parent / counterpart / 'preflight.json'
        peer_record = read_json(peer)
        args_ref = read_json(peer.parent / 'args.json')
        here = vars(args).copy()
        for key in ('output_dir', 'screen_geometry_category_weights'):
            args_ref.pop(key)
            here.pop(key)
        if (args_ref != here or any(peer_record[key] != identity[key]
                                    for key in ('initial_state_sha256', 'plan_sha256', 'commit', 'fold'))):
            raise ValueError('Matched arms initialize differently')
        schedule = dict(max_optimizer_steps_per_fold=budget['updates_per_arm'])
        endpoint = fit(dict(schedule=schedule), identity, args, model.to(device), criterion.to(device),
                       train, device, cli.output)
        write_json(cli.output / 'status.json', dict(state='evaluating_terminal_fold'))
        report = score(model, post, data, args, device, strata)
        write_json(destination, dict(**identity, **report, state='complete', formal=False,
                                     optimizer_updates=budget['updates_per_arm'],
                                     checkpoint=endpoint.name, checkpoint_sha256=file_sha256(endpoint)))
        write_json(cli.output / 'status.json', dict(state='complete'))


if __name__ == '__main__':
    main()
