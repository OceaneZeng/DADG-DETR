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
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.probe_formal_top50_coverage import verified, voc_boxes
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.run_s_task1_fresh_reference import checked_cohort
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


BUCKETS = (
    'final_geometry_available_but_missed_by_joint_top50',
    'active_encoder_geometry_present_but_no_final_geometry',
    'no_active_encoder_geometry_and_no_final_geometry',
)


def prepare_fold(plan, fold, source, root, released):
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
    # The native runner uses the lightweight validation transform independently of the backbone.
    data = build_calibration_dataset(root, Path(ref['heldout']['path']), lightweight=True)
    if len(data) != 1024:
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


@torch.inference_mode()
def trace(model, post, data, settings, device, expected):
    predictions, rows = {}, []
    for index, (samples, targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target = targets[0]
        image_id = int(target['image_id'])
        size = target['orig_size'].view(1, 2).to(device)
        height, width = size[0].tolist()
        outputs = model(samples.to(device))
        encoder, decoder, slots = layer_boxes(outputs, size.new_tensor([width, height, width, height]), settings['dec_layers'])
        row = post(outputs, size)[0]
        predictions[image_id] = {key: row[key].cpu() for key in ('boxes', 'labels', 'scores')}
        emitted, labels = voc_boxes(row['boxes']), row['labels'].cpu().numpy()
        for ann in data.coco.imgToAnns[image_id]:
            if not any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                rows.append(target_trace(ann, encoder, decoder, slots, emitted, labels, post.known_ids))
        if index == 1 or index % 128 == 0:
            print(f'Traced {index}/{len(data)} images', flush=True)
    metrics = evaluate_author_benchmark(predictions, data.coco, post.known_ids, [], post.known_ids, settings['owod_evaluation'])
    expected_metrics = expected['terminal_metrics']
    if metrics.keys() != expected_metrics.keys() or any(
            not isclose(value, expected_metrics[key], abs_tol=1e-10, rel_tol=0) for key, value in metrics.items()):
        raise ValueError(f'Native terminal metrics differ from the archived replay: {metrics}')
    summaries = {}
    for role, baseline in expected['target_coverage'].items():
        subset = [row for row in rows if row['role'] == role]
        outcomes = Counter('correctly_typed_emitted_geometry' if row['correct_typed_top50']
                           else 'emitted_geometry_different_label' if row['any_emitted_geometry']
                           else 'no_emitted_geometry' for row in subset)
        if dict(outcomes, ordinary_targets=len(subset)) != baseline:
            raise ValueError(f'Native target attribution differs from the archived {role} replay')
        buckets = Counter(row['miss_bucket'] for row in subset if row['miss_bucket'])
        summaries[role] = dict(
            native_target_counts=baseline, typed_misses=sum(buckets.values()),
            miss_buckets={name: buckets[name] for name in BUCKETS},
            encoder_hits=sum(row['encoder_hit'] for row in subset),
            decoder_any_query_hits=[sum(row['decoder_any_query_hits'][i] for row in subset) for i in range(settings['dec_layers'])],
            encoder_slot_hits=[sum(row['strongest_encoder_slot_hits'][i] for row in subset if row['encoder_hit'])
                               for i in range(settings['dec_layers'])],
        )
    return dict(metrics=metrics, target_geometry=summaries, targets=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--native-reference-plan', type=Path, required=True)
    parser.add_argument('--native-replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    if (plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
        plan['budget']['optimizer_updates']) != ('s-owodb', 1, False, 2048, 0):
        raise ValueError('Expected the sealed two-fold frozen S Task 1 geometry trace')
    manifest = checked(**plan['manifest'])
    root = resolve_image_root(Path(plan['manifest']['path']).resolve(), manifest)
    native = checked(args.native_reference_plan, plan['reference_plan']['sha256'])
    expected = checked(args.native_replay, plan['native_replay']['sha256'])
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
        reports, proxy = {}, {}
        forwards = 0
        for fold in ('visible_even', 'visible_odd'):
            model, post, data, settings = prepare_fold(plan, fold, source, root, set(manifest['stages'][0]['classes']))
            if args.preflight:
                reports[fold] = dict(images=len(data), native_eval_transform='lightweight', model_loaded_strictly=True)
            else:
                report = trace(model.to(device), post, data, settings, device, expected['folds'][fold])
                artifact = args.output / f'{fold}.json'
                write_json(artifact, report)
                reports[fold] = dict(path=str(artifact), sha256=file_sha256(artifact),
                                     metrics=report['metrics'], target_geometry=report['target_geometry'])
                proxy[fold] = report['target_geometry']['released_masked_proxy']
                forwards += len(data)
            del model
        if not args.preflight and forwards != plan['budget']['model_forwards']:
            raise ValueError('Frozen forward budget changed')
        directions = [bucket for bucket in BUCKETS if proxy and all(
            row['miss_buckets'][bucket] >= 100 and 5 * row['miss_buckets'][bucket] >= 3 * row['typed_misses']
            for row in proxy.values())]
        write_json(path, dict(state='complete', formal=False, plan_sha256=args.plan_sha256, model_forwards=forwards,
                              optimizer_updates=0, folds=reports, qualifying_directions=directions,
                              slot_semantics='The chosen encoder box supplies a center reference and features to that decoder slot.'))
        print(path, flush=True)


if __name__ == '__main__':
    main()
