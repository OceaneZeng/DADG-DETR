"""Trace native proposal and decoder geometry on the two frozen S Task 1 references."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from math import isclose
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import verified, voc_boxes
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.diagnostics.run_s_task1_fresh_reference import checked_cohort
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


BUCKETS = (
    'final_geometry_available_but_missed_by_joint_top50',
    'active_encoder_geometry_present_but_no_final_geometry',
    'no_active_encoder_geometry_and_no_final_geometry',
)
STAGES = ('dense', 'shortlist', 'active')


def prepare_fold(plan, fold, source, root, released, prospective=None):
    ref = plan['folds'][fold]
    settings = checked(**ref['settings'])
    settings['device'] = 'cpu'
    report = checked(**ref['comparison'])
    holdout = checked(**ref['heldout'])
    official_scope = source['rosters']['folds'][fold]
    roles = ('visible_holdout', 'proxy_holdout')
    sealed = [checked_cohort(source['receipt']['folds'][f'{fold}/{role}'], root, official_scope[role])[1]
              for role in roles]
    for key in ('images', 'annotations', 'categories'):
        merged = sorted(sealed[0][key] + sealed[1][key], key=lambda row: row['id'])
        if holdout[key] != merged:
            raise ValueError(f'Changed {fold} holdout {key}')
    specification = settings['owod_evaluation']
    if ({ann['category_id'] for ann in holdout['annotations']} != released
            or [row['owod_source_id'] for row in holdout['images']] != specification['image_source_ids']
            or specification['ap_mode'] != 'voc2007_11point' or specification['iou_threshold'] != .5
            or settings['owod_known_class_ids'] != official_scope['visible']
            or report['fold'] != fold or report['plan_sha256'] != plan['reference_plan']['sha256']
            or report['checkpoint_sha256'] != ref['checkpoint']['sha256'] or not report['passed']):
        raise ValueError(f'Changed fixed S Task 1 reference: {fold}')
    heldout_path = Path(ref['heldout']['path'])
    image_count = 1024
    if prospective is not None:
        visible, proxy = [prospective['folds'][f'{fold}/{role}'] for role in roles]
        merged = prospective['folds'][f'{fold}/holdout']
        heldout_path, holdout = checked_cohort(merged, root, merged)
        cohorts = [checked(entry['path'], entry['sha256']) for entry in (visible, proxy)]
        for key in ('images', 'annotations', 'categories'):
            if holdout[key] != sorted(cohorts[0][key] + cohorts[1][key], key=lambda row: row['id']):
                raise ValueError(f'Changed prospective {fold} holdout {key}')
        visible_classes = set(official_scope['visible'])
        for entry, categories in zip(cohorts, (visible_classes, released - visible_classes), strict=True):
            if {ann['category_id'] for ann in entry['annotations']} != categories:
                raise ValueError(f'Changed prospective {fold} class roles')
        if (visible['images'], proxy['images'], merged['images']) != (128, 384, 512):
            raise ValueError(f'Changed prospective {fold} image budget')
        image_count = merged['images']
        settings['owod_evaluation'] = dict(specification, test_split='s_task1_prospective_training_source',
                                           image_source_ids=merged['source_ids'])
    # The native runner uses the lightweight validation transform independently of the backbone.
    data = build_calibration_dataset(root, heldout_path, lightweight=True)
    if len(data) != image_count:
        raise ValueError(f'Changed fixed scoring image count: {fold}')
    checkpoint = torch.load(verified(ref['checkpoint']), map_location='cpu', weights_only=True)
    identity = checkpoint['identity']
    if (not checkpoint['diagnostic_only'] or checkpoint['rounds_done'] != 4 or identity['fold'] != fold
            or identity['args_sha256'] != ref['settings']['sha256']
            or identity['plan_sha256'] != report['plan_sha256'] or identity['commit'] != report['commit']):
        raise ValueError(f'Unexpected checkpoint chain: {fold}')
    model, _, postprocessors = build(Namespace(**settings))
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    post = postprocessors['bbox']
    if (model.known_ids != post.known_ids or post.max_detections != 50
            or not settings['aux_loss'] or not hasattr(model.detr.transformer, 'instance_proposals')):
        raise ValueError(f'Native class mask, proposal path or auxiliary decoding changed: {fold}')
    return model, post, data, settings


def layer_boxes(outputs, scale, count):
    geometry = outputs['geometry']
    slots = torch.where(geometry['active'][0])[0]
    cells = geometry['chosen'][0, slots]
    layers = [*outputs['aux_outputs'], outputs]
    if len(layers) != count or not geometry['valid'][0, cells].all() or len(cells.unique()) != len(cells):
        raise ValueError('The native active encoder cells or decoder layer count changed')
    encoder = voc_boxes(box_cxcywh_to_xyxy(geometry['boxes'][0, cells]) * scale).reshape(-1, 4)
    decoder = [voc_boxes(box_cxcywh_to_xyxy(layer['pred_boxes'][0]) * scale) for layer in layers]
    return encoder, decoder, slots.tolist()


def target_trace(ann, encoder, decoder, slots, emitted, labels, known):
    truth = np.asarray(ann['voc_bbox'])
    source_scores = overlaps(truth, encoder)
    decoder_hits = np.asarray([overlaps(truth, boxes) > .50 for boxes in decoder])
    emitted_hits = overlaps(truth, emitted) > .50
    category = ann['category_id']
    role = 'visible' if category in known else 'released_masked_proxy'
    typed = bool((emitted_hits & (labels == (category if role == 'visible' else 91))).any())
    encoder_hit = bool((source_scores > .50).any())
    layer_hits = decoder_hits.any(1).tolist()
    if typed and not layer_hits[-1]:
        raise ValueError(f'Emitted box is absent from native final geometry: {ann["id"]}')
    same_slot = None
    if encoder_hit:
        same_slot = decoder_hits[:, slots[int(source_scores.argmax())]].tolist()
    bucket = None
    if not typed:
        if layer_hits[-1]:
            bucket = BUCKETS[0]
        else:
            bucket = BUCKETS[1] if encoder_hit else BUCKETS[2]
    return dict(annotation_id=ann['id'], image_id=ann['image_id'], category=category, role=role,
                correct_typed_top50=typed, any_emitted_geometry=bool(emitted_hits.any()), encoder_hit=encoder_hit,
                decoder_any_query_hits=layer_hits, strongest_encoder_slot_hits=same_slot, miss_bucket=bucket)


def dense_target_trace(annotations, geometry, selector, scale):
    valid = torch.where(geometry['valid'][0])[0]
    active = geometry['chosen'][0, geometry['active'][0]]
    priority = geometry['logits'][0]
    if selector.rank_within_level:
        priority = selector.within_level_scores(priority, geometry['masks'], 0)
    quota = geometry['chosen'].shape[1]
    shortlist = valid[priority[valid].topk(min(len(valid), quota * selector.shortlist_multiplier)).indices]
    if not len(valid) or not torch.isin(active, shortlist).all():
        raise ValueError('The reconstructed shortlist does not contain every native active cell')
    coords = box_cxcywh_to_xyxy(geometry['boxes'][0]) * scale
    dense = voc_boxes(coords[valid])
    if not np.isfinite(dense).all():
        raise ValueError('The dense valid proposal grid contains nonfinite boxes')
    groups = (dense, dense[torch.searchsorted(valid, shortlist).cpu().numpy()],
              dense[torch.searchsorted(valid, active).cpu().numpy()])
    readings = {}
    for annotation in annotations:
        truth = np.asarray(annotation['voc_bbox'])
        readings[annotation['id']] = {stage: float(overlaps(truth, boxes).max(initial=0.))
                                      for stage, boxes in zip(STAGES, groups)}
    return readings


def dense_summary(rows, maxima):
    summary = {}
    for group, subset in (
        ('fixed_proxy_miss_bucket', [row for row in rows if row['role'] == 'released_masked_proxy'
                                    and row['miss_bucket'] == BUCKETS[2]]),
        ('visible_reference', [row for row in rows if row['role'] == 'visible']),
    ):
        hits = Counter()
        for row in subset:
            values = maxima[row['annotation_id']]
            if ((values['active'] > .5) != row['encoder_hit']
                    or not values['active'] <= values['shortlist'] <= values['dense']):
                raise ValueError(f'Native active or nested proposal coverage differs for {row["annotation_id"]}')
            hits.update(stage for stage in STAGES if values[stage] > .5)
        summary[group] = dict(targets=len(subset), hits={stage: hits[stage] for stage in STAGES})
    return summary


@torch.inference_mode()
def trace(model, post, data, settings, device, expected, dense_reference=None, *, measure_dense=False):
    predictions, rows = {}, []
    frozen_rows = {} if dense_reference is None else {row['annotation_id']: row for row in dense_reference['targets']}
    measure_dense = measure_dense or dense_reference is not None
    maxima = {}
    for index, (samples, targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target = targets[0]
        image_id = int(target['image_id'])
        size = target['orig_size'].view(1, 2).to(device)
        height, width = size[0].tolist()
        outputs = model(samples.to(device))
        scale = size.new_tensor([width, height, width, height])
        encoder, decoder, slots = layer_boxes(outputs, scale, settings['dec_layers'])
        row = post(outputs, size)[0]
        predictions[image_id] = {key: row[key].cpu() for key in ('boxes', 'labels', 'scores')}
        emitted, labels = voc_boxes(row['boxes']), row['labels'].cpu().numpy()
        dense_annotations = []
        for ann in data.coco.imgToAnns[image_id]:
            if not any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                traced = target_trace(ann, encoder, decoder, slots, emitted, labels, post.known_ids)
                rows.append(traced)
                if dense_reference is not None and traced != frozen_rows.get(ann['id']):
                    raise ValueError(f'Archived geometry attribution differs for {ann["id"]}')
                if measure_dense:
                    if traced['role'] == 'visible' or traced['miss_bucket'] == BUCKETS[2]:
                        dense_annotations.append(ann)
        if dense_annotations:
            maxima.update(dense_target_trace(dense_annotations, outputs['geometry'],
                                             model.detr.transformer.instance_proposals, scale))
        if index == 1 or index % 128 == 0:
            print(f'Traced {index}/{len(data)} images', flush=True)
    if predictions.keys() != set(data.ids):
        raise ValueError('Native predictions did not cover the sealed cohort')
    metrics = evaluate_author_benchmark(predictions, data.coco, post.known_ids, [], post.known_ids, settings['owod_evaluation'])
    if expected is not None:
        expected_metrics = expected['terminal_metrics']
        if metrics.keys() != expected_metrics.keys() or any(
                not isclose(value, expected_metrics[key], abs_tol=1e-10, rel_tol=0) for key, value in metrics.items()):
            raise ValueError(f'Native terminal metrics differ from the archived replay: {metrics}')
    summaries = {}
    for role in ('visible', 'released_masked_proxy'):
        subset = [row for row in rows if row['role'] == role]
        outcomes = Counter('correctly_typed_emitted_geometry' if row['correct_typed_top50']
                           else 'emitted_geometry_different_label' if row['any_emitted_geometry']
                           else 'no_emitted_geometry' for row in subset)
        counts = dict(outcomes, ordinary_targets=len(subset))
        if expected is not None and counts != expected['target_coverage'][role]:
            raise ValueError(f'Native target attribution differs from the archived {role} replay')
        buckets = Counter(row['miss_bucket'] for row in subset if row['miss_bucket'])
        summaries[role] = dict(
            native_target_counts=counts, typed_misses=sum(buckets.values()),
            miss_buckets={name: buckets[name] for name in BUCKETS},
            encoder_hits=sum(row['encoder_hit'] for row in subset),
            decoder_any_query_hits=[sum(row['decoder_any_query_hits'][i] for row in subset) for i in range(settings['dec_layers'])],
            encoder_slot_hits=[sum(row['strongest_encoder_slot_hits'][i] for row in subset if row['encoder_hit'])
                               for i in range(settings['dec_layers'])],
        )
    report = dict(metrics=metrics, target_geometry=summaries, targets=rows)
    if dense_reference is not None and report != dense_reference:
        raise ValueError('The native metrics, target order or geometry summary differs from the archived trace')
    if measure_dense:
        report['dense_coverage'] = dense_summary(rows, maxima)
        report['proposal_max_iou'] = maxima
    return report


def dense_baselines(args, plan):
    dense_plan = checked(args.dense_plan, args.dense_plan_sha256)
    budget = dense_plan['budget']
    if ((dense_plan['protocol'], dense_plan['task'], dense_plan['formal']) != ('s-owodb', 1, False)
            or (budget['maximum_model_forwards'], budget['optimizer_updates'], budget['effective_batch'],
                budget['rtx3090_count']) != (2048, 0, 1, 1)
            or dense_plan['parent_trace_plan']['sha256'] != args.plan_sha256):
        raise ValueError('Expected the registered frozen dense encoder plan')
    baseline = checked(args.archived_trace / 'comparison.json', dense_plan['paired_result']['sha256'])
    if (baseline['state'] != 'complete' or baseline['formal'] or baseline['plan_sha256'] != args.plan_sha256
            or baseline['model_forwards'] != plan['budget']['model_forwards'] or baseline['optimizer_updates'] != 0):
        raise ValueError('The paired frozen geometry comparison differs from the registered parent')
    reports = {}
    for fold in ('visible_even', 'visible_odd'):
        digest = dense_plan['fold_role_artifacts'][fold]['sha256']
        reports[fold] = checked(args.archived_trace / f'{fold}.json', digest)
        proxy = reports[fold]['target_geometry']['released_masked_proxy']
        if (digest != baseline['folds'][fold]['sha256']
                or proxy['miss_buckets'][BUCKETS[2]] != dense_plan['motivation'][fold]['no_active_encoder_and_no_final']):
            raise ValueError(f'The fixed proxy miss bucket differs for {fold}')
    return reports


def prospective_inputs(args):
    plan = checked(args.prospective_plan, args.prospective_plan_sha256)
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], plan['parent_trace_plan']['sha256'])
            != ('s-owodb', 1, False, args.plan_sha256)
            or (budget['model_forwards'], budget['optimizer_updates'], budget['effective_batch'],
                budget['rtx3090_count'], budget['images_per_fold']) != (1024, 0, 1, 1, 512)):
        raise ValueError('Expected the registered prospective S Task 1 replay')
    receipt = checked(**plan['materialization'])
    old = checked(**plan['previous_size_readout'])['size_effect']
    if ((receipt['state'], receipt['formal'], receipt['content_disjoint'], receipt['witness_images'])
            != ('complete', False, True, 1024) or old['outcome'] != 'residual_fold_difference'
            or old['standardized']['visible_even'] <= old['standardized']['visible_odd']):
        raise ValueError('Changed prospective cohort or historical disparity evidence')
    return receipt


@torch.inference_mode()
def crossed_trace(model, data, original, device):
    selector = model.detr.transformer.instance_proposals
    paired = {}
    sizes = {name: Counter() for name in ('all', 'small', 'medium', 'large')}
    for step, (samples, targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target = targets[0]
        image_id = int(target['image_id'])
        height, width = target['orig_size'].tolist()
        output = model(samples.to(device))
        annotations = [ann for ann in data.coco.imgToAnns[image_id] if ann['id'] in original]
        if annotations:
            scale = output['pred_boxes'].new_tensor([width, height, width, height])
            readings = dense_target_trace(annotations, output['geometry'], selector, scale)
            for ann in annotations:
                key = ann['id']
                before, after = original[key], readings[key]
                if key in paired or not 0 <= after['active'] <= after['shortlist'] <= after['dense'] <= 1:
                    raise ValueError(f'Changed crossed coverage identity or proposal geometry: {key}')
                width, height = ann['bbox'][2:]
                area = width * height
                size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
                paired[key] = dict(image_id=image_id, category=ann['category_id'], size=size, original=before, crossed=after)
                for stratum in ('all', size):
                    sizes[stratum]['targets'] += 1
                    for stage in STAGES:
                        old, new = before[stage] > .50, after[stage] > .50
                        sizes[stratum].update({f'{stage}_original': old, f'{stage}_crossed': new,
                                              f'{stage}_gained': new and not old, f'{stage}_lost': old and not new})
        if step == 1 or step % 128 == 0:
            print(f'Crossed {step}/{len(data)} images', flush=True)
    if paired.keys() != original.keys():
        raise ValueError('Crossed replay missed registered proxy targets')
    return dict(targets=paired, sizes=sizes)


def crossed_readout(args, plan, source, root, released, prospective, device):
    work = checked(args.crossed_plan, args.crossed_plan_sha256)
    budget = work['budget']
    checked(**work['prospective_plan'])
    baseline = checked(**work['prospective_result'])
    if ((work['protocol'], work['task'], work['formal'], budget['maximum_model_forwards'], budget['optimizer_updates'],
         budget['effective_batch'], budget['rtx3090_count']) != ('s-owodb', 1, False, 1024, 0, 1, 1)
            or work['prospective_plan']['sha256'] != args.prospective_plan_sha256
            or baseline['prospective_plan_sha256'] != args.prospective_plan_sha256
            or baseline['formal'] or baseline['state'] != 'complete' or baseline['model_forwards'] != 1024
            or not baseline['disparity_repeated'] or baseline['qualifying_directions']):
        raise ValueError('Expected the sealed crossed S Task 1 diagnostic')
    reports, forwards = {}, 0
    for fold, other in (('visible_even', 'visible_odd'), ('visible_odd', 'visible_even')):
        model, post, _, _ = prepare_fold(plan, other, source, root, released, prospective)
        holdout = prospective['folds'][f'{fold}/holdout']
        path, payload = checked_cohort(holdout, root, holdout)
        data = build_calibration_dataset(root, path, lightweight=True)
        base = baseline['folds'][fold]
        archived = checked(base['path'], base['sha256'])
        annotations = {ann['id']: ann for ann in payload['annotations']}
        original = {}
        for row in archived['targets']:
            if row['role'] != 'released_masked_proxy' or row['miss_bucket'] != BUCKETS[2]:
                continue
            key = row['annotation_id']
            ann = annotations[key]
            if (ann['image_id'] != row['image_id'] or ann['category_id'] != row['category']
                    or ann['category_id'] not in post.known_ids or key in original):
                raise ValueError(f'Changed sealed target role when crossing {fold}: {key}')
            original[key] = archived['proposal_max_iou'][str(key)]
        expected = base['dense_coverage']['fixed_proxy_miss_bucket']
        if (len(data) != 512 or len(original) != expected['targets'] or not original
                or any(sum(row[stage] > .50 for row in original.values()) != expected['hits'][stage] for stage in STAGES)):
            raise ValueError(f'Changed archived proxy miss bucket in {fold}')
        if args.preflight:
            reports[fold] = dict(images=len(data), targets=len(original), checkpoint_fold=other)
        else:
            report = crossed_trace(model.to(device), data, original, device)
            artifact = args.output / f'{fold}.json'
            write_json(artifact, report)
            total = report['sizes']['all']
            reports[fold] = dict(path=str(artifact), sha256=file_sha256(artifact), sizes=report['sizes'], checkpoint_fold=other,
                                 dense_difference=(total['dense_crossed'] - total['dense_original']) / total['targets'])
            forwards += len(data)
        del model
    if not args.preflight and forwards != 1024:
        raise ValueError('Crossed geometry forward budget changed')
    decision = None
    if not args.preflight:
        deltas = [row['dense_difference'] for row in reports.values()]
        if all(delta >= .10 for delta in deltas):
            decision = 'separate_within_fold_supervision_study'
        elif all(abs(delta) < .05 for delta in deltas):
            decision = 'characterize_image_and_category_mix'
    return dict(state='complete', formal=False, crossed_plan_sha256=args.crossed_plan_sha256,
                prospective_plan_sha256=args.prospective_plan_sha256, model_forwards=forwards,
                optimizer_updates=0, folds=reports, decision=decision)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--native-reference-plan', type=Path, required=True)
    parser.add_argument('--native-replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--dense-plan', type=Path)
    parser.add_argument('--dense-plan-sha256')
    parser.add_argument('--archived-trace', type=Path)
    parser.add_argument('--prospective-plan', type=Path)
    parser.add_argument('--prospective-plan-sha256')
    parser.add_argument('--crossed-plan', type=Path)
    parser.add_argument('--crossed-plan-sha256')
    args = parser.parse_args()
    dense_args = (args.dense_plan, args.dense_plan_sha256, args.archived_trace)
    if any(dense_args) and not all(dense_args):
        parser.error('Dense coverage requires the hashed plan and archived native trace')
    if bool(args.prospective_plan) != bool(args.prospective_plan_sha256) or (args.prospective_plan and any(dense_args)):
        parser.error('Prospective coverage requires its own hashed plan')
    if bool(args.crossed_plan) != bool(args.crossed_plan_sha256) or (args.crossed_plan and not args.prospective_plan):
        parser.error('Crossed coverage requires the prospective and crossed plan digests')
    plan = checked(args.plan, args.plan_sha256)
    if (plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
        plan['budget']['optimizer_updates']) != ('s-owodb', 1, False, 2048, 0):
        raise ValueError('Expected the sealed two-fold frozen S Task 1 geometry trace')
    manifest = checked(**plan['manifest'])
    root = resolve_image_root(Path(plan['manifest']['path']).resolve(), manifest)
    native = checked(args.native_reference_plan, plan['reference_plan']['sha256'])
    expected = checked(args.native_replay, plan['native_replay']['sha256'])
    dense = dense_baselines(args, plan) if args.dense_plan is not None else {}
    prospective = prospective_inputs(args) if args.prospective_plan else None
    if prospective:
        from tools.analysis.s_task1_dense_size_readout import size_effect, stratify
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != native['server_inputs']['extension_sha256']:
        raise ValueError('Use the registered repository CUDA extension')
    source = {key: checked(**native['server_inputs'][name])
              for key, name in (('receipt', 'materialization'), ('rosters', 'rosters'))}
    if source['receipt']['plan_sha256'] != native['server_inputs']['rosters']['sha256']:
        raise ValueError('The original paired roster and content receipt differ')
    device = torch.device('cpu' if args.preflight else 'cuda:0')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not args.preflight and (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                               or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use a verified idle RTX 3090 by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        path = args.output / ('preflight.json' if args.preflight else 'comparison.json')
        if path.exists():
            raise FileExistsError(path)
        if args.crossed_plan:
            report = crossed_readout(args, plan, source, root, set(manifest['stages'][0]['classes']), prospective, device)
            write_json(path, report)
            print(path, flush=True)
            return
        reports, proxy, stratified = {}, {}, {}
        forwards = 0
        for fold in ('visible_even', 'visible_odd'):
            model, post, data, settings = prepare_fold(plan, fold, source, root, set(manifest['stages'][0]['classes']), prospective)
            if args.preflight:
                reports[fold] = dict(images=len(data), native_eval_transform='lightweight', model_loaded_strictly=True)
            else:
                replay = None if prospective else expected['folds'][fold]
                report = trace(model.to(device), post, data, settings, device, replay, dense.get(fold),
                               measure_dense=prospective is not None)
                artifact = args.output / f'{fold}.json'
                write_json(artifact, report)
                reports[fold] = dict(path=str(artifact), sha256=file_sha256(artifact),
                                     metrics=report['metrics'], target_geometry=report['target_geometry'])
                if dense or prospective:
                    reports[fold]['dense_coverage'] = report['dense_coverage']
                if prospective:
                    entry = prospective['folds'][f'{fold}/holdout']
                    holdout = checked(entry['path'], entry['sha256'])
                    stratified[fold] = stratify(report, holdout, report['dense_coverage'])
                proxy[fold] = report['target_geometry']['released_masked_proxy']
                forwards += len(data)
            del model
        if not args.preflight and forwards != (1024 if prospective else plan['budget']['model_forwards']):
            raise ValueError('Frozen forward budget changed')
        directions = [bucket for bucket in BUCKETS if proxy and all(
            row['miss_buckets'][bucket] >= 100 and 5 * row['miss_buckets'][bucket] >= 3 * row['typed_misses']
            for row in proxy.values())]
        result = dict(state='complete', formal=False, plan_sha256=args.plan_sha256, model_forwards=forwards,
                      optimizer_updates=0, folds=reports, qualifying_directions=directions,
                      slot_semantics='The chosen encoder box supplies a center reference and features to that decoder slot.')
        if dense or prospective:
            result['qualifying_directions'] = []
        if dense:
            result['dense_plan_sha256'] = args.dense_plan_sha256
        if prospective:
            result['prospective_plan_sha256'] = args.prospective_plan_sha256
        if stratified:
            reading = size_effect(stratified)
            adjusted = reading.get('standardized')
            repeated = None if adjusted is None else adjusted['visible_even'] - adjusted['visible_odd'] >= .10
            result.update(stratified=stratified, size_effect=reading, disparity_repeated=repeated)
        if dense or prospective:
            if not args.preflight:
                fixed = [entry['dense_coverage']['fixed_proxy_miss_bucket'] for entry in reports.values()]
                if all(row['targets'] and 5 * row['hits']['dense'] >= 3 * row['targets'] for row in fixed):
                    result['qualifying_directions'] = ['proposal_selection']
                elif all(row['targets'] and 5 * row['hits']['dense'] <= 2 * row['targets'] for row in fixed):
                    result['qualifying_directions'] = ['dense_proposal_geometry']
        write_json(path, result)
        print(path, flush=True)


if __name__ == '__main__':
    main()
