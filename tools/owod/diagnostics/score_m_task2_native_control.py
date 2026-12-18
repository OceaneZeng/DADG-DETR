"""Compare the two frozen native M Task 2 checkpoints on the registered panels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
from statistics import median

from filelock import FileLock
import numpy as np
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.owod.diagnostics.diagnose_learning import evaluate_views, make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import voc_boxes
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy


def observe_current(coco, known, current, rows):
    def collect(outputs, targets, batch, score_tables):
        (scores, categories, top_indices), = score_tables
        categories = categories.tolist()
        for index, image_id in batch.items():
            height, width = targets[index]['orig_size'].tolist()
            scale = scores.new_tensor([width, height, width, height])
            boxes = voc_boxes(box_cxcywh_to_xyxy(outputs['pred_boxes'][index]) * scale)
            emitted = top_indices[index].cpu().numpy()
            selected_slots, selected_cols = divmod(emitted, len(categories))
            selected_labels = np.asarray(categories)[selected_cols]
            scores_for_image = scores[index]
            cutoff = scores_for_image.flatten()[top_indices[index][-1]]
            logits = outputs['pred_logits'][index][:, known]
            objectness = outputs['pred_objectness'][index].sigmoid()
            for ann in coco.imgToAnns[image_id]:
                category = ann['category_id']
                if category not in current or any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                    continue
                hit = overlaps(np.asarray(ann['voc_bbox']), boxes) > .50
                row = dict(image_id=image_id, annotation_id=ann['id'], category=category,
                           typed_top50=bool((hit[selected_slots] & (selected_labels == category)).any()),
                           geometry_retained=bool(hit.any()), cutoff=float(cutoff))
                if row['geometry_retained']:
                    matching = torch.as_tensor(np.flatnonzero(hit), device=scores.device)
                    class_col, score_col = known.index(category), categories.index(category)
                    slot = matching[scores_for_image[matching, score_col].argmax()]
                    best = scores_for_image[slot, score_col]
                    rank = (logits[matching] > logits[matching, class_col, None]).sum(dim=-1) + 1
                    row.update(class_rank=int(rank.min()), best_joint_query_class_rank=int(
                                   (logits[slot] > logits[slot, class_col]).sum()) + 1,
                               class_probability=float(logits[slot, class_col].sigmoid()),
                               objectness=float(objectness[slot]), score=float(best), margin=float(best - cutoff))
                if ann['id'] in rows:
                    raise ValueError('Duplicate Current target in prospective scoring')
                rows[ann['id']] = row
    return collect


def analysis(increment, finetune):
    if increment.keys() != finetune.keys():
        raise ValueError('The Current target identities differ across the scoring endpoints')
    lost = [(before, finetune[key]) for key, before in increment.items()
            if before['typed_top50'] and not finetune[key]['typed_top50']]
    retained = [(before, after) for before, after in lost if after['geometry_retained']]
    rank_one = [(before, after) for before, after in retained if after['class_rank'] == 1]
    score_decreases = sum(after['score'] < before['score'] for before, after in rank_one)
    passed = (len(retained) >= 12 and 5 * len(rank_one) >= 3 * len(retained)
              and 5 * score_decreases >= 4 * len(rank_one))
    deltas = {key: median(after[key] - before[key] for before, after in rank_one) if rank_one else None
              for key in ('class_probability', 'objectness', 'score', 'cutoff', 'margin')}
    return dict(lost_typed_top50=len(lost), lost_with_geometry=len(retained), rank_one=len(rank_one),
                rank_one_score_decreases=score_decreases, rank_one_median_deltas=deltas, gate_passed=passed)


def prepare_geometry(args, trained):
    plan = checked(args.geometry_plan, args.geometry_plan_sha256)
    budget = plan['budget']
    receipt = checked(**plan['train_receipt'])
    baseline = checked(**plan['prospective_comparison'])
    misses = checked(**plan['current_miss_result'])
    if ((plan['protocol'], plan['task'], plan['formal'], budget['maximum_model_forwards'],
         budget['optimizer_updates'], budget['effective_batch'], budget['rtx3090_count']) != ('m-owodb', 2, False, 384, 0, 1, 1)
            or receipt != trained or plan['frozen_checkpoint'] != trained['endpoints']['increment']
            or baseline['training_receipt_sha256'] != args.training_receipt_sha256 or baseline['plan_sha256'] != args.plan_sha256
            or baseline['gate_passed'] or misses['qualifying'] != ['no_final_geometry']):
        raise ValueError('Changed fixed M Task 2 geometry readout inputs')
    return baseline['reports']['increment'], misses['phases']['increment']


def observe_geometry(model, coco, fixed, collect_native, rows):
    from tools.owod.diagnostics.trace_s_task1_proxy_geometry import dense_target_trace, layer_boxes

    selector = model.detr.transformer.instance_proposals
    count = model.detr.transformer.decoder.num_layers

    def collect(outputs, targets, batch, score_tables):
        collect_native(outputs, targets, batch, score_tables)
        for index, image_id in batch.items():
            annotations = [ann for ann in coco.imgToAnns[image_id] if str(ann['id']) in fixed]
            if not annotations:
                continue
            height, width = targets[index]['orig_size'].tolist()
            scale = outputs['pred_boxes'].new_tensor([width, height, width, height])
            _, layers, _ = layer_boxes(outputs, scale, count)
            proposals = dense_target_trace(annotations, outputs['geometry'], selector, scale)
            for ann in annotations:
                target = str(ann['id'])
                truth = np.asarray(ann['voc_bbox'])
                layer_hits = [bool((overlaps(truth, layer) > .50).any()) for layer in layers]
                if target in rows or layer_hits[-1]:
                    raise ValueError(f'Changed fixed target geometry or identity: {target}')
                width, height = ann['bbox'][2:]
                area = width * height
                size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
                rows[target] = dict(image_id=image_id, category=ann['category_id'], size=size,
                                    encoder_max_iou=proposals[ann['id']], decoder_hits=layer_hits)
    return collect


def stage_counts(geometry):
    summaries = defaultdict(Counter)
    for row in geometry.values():
        hits = {stage: value > .50 for stage, value in row['encoder_max_iou'].items()}
        hits.update({f'decoder_{i}': value for i, value in enumerate(row['decoder_hits'], 1)})
        for size in ('all', row['size']):
            summaries[size].update(targets=1, **hits)
    return summaries


def fresh_scoring_folds(args, plan, trained):
    fresh = checked(args.fresh_plan, args.fresh_plan_sha256)
    locked = checked(**fresh['formal_parent_lock'])
    quarantine = checked(**fresh['fit_quarantine'])
    heldout = checked(**fresh['sealed_holdout'])
    if ((fresh['protocol'], fresh['task'], fresh['formal'], fresh['scope']) != ('m-owodb', 2, False, 'fresh_native_scoring')
            or fresh['original_fit_plan_sha256'] != args.plan_sha256
            or fresh['training_receipt_sha256'] != args.training_receipt_sha256
            or fresh['frozen_checkpoints'] != trained['endpoints']
            or locked['state'] != 'locked'
            or locked['checkpoint']['sha256'] != plan['parent']['fresh_formal_parent']['sha256']
            or locked['official_protocol_manifest']['sha256'] != plan['data_manifest']['sha256']
            or not quarantine['passed'] or quarantine['holdout_sha256'] != fresh['sealed_holdout']['sha256']
            or set(quarantine['fit']) != {'increment', 'balanced_finetune'}
            or any(row['source_overlap'] or row['byte_overlap'] for row in quarantine['fit'].values())
            or heldout['state'] != 'complete' or set(heldout['folds']) != {'panel-a', 'panel-b'}):
        raise ValueError('Changed locked-parent Task 2 control, heldout or fit quarantine')
    return heldout['folds']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--training-receipt', type=Path, required=True)
    parser.add_argument('--training-receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--geometry-plan', type=Path)
    parser.add_argument('--geometry-plan-sha256')
    parser.add_argument('--fresh-plan', type=Path)
    parser.add_argument('--fresh-plan-sha256')
    args = parser.parse_args()
    if bool(args.geometry_plan) != bool(args.geometry_plan_sha256):
        parser.error('Geometry coverage requires its registered plan and digest')
    if bool(args.fresh_plan) != bool(args.fresh_plan_sha256) or (args.fresh_plan and args.geometry_plan):
        parser.error('Fresh native scoring requires its own registered plan and digest')
    plan = checked(args.plan, args.plan_sha256)
    trained = checked(args.training_receipt, args.training_receipt_sha256)
    if (plan['protocol'], plan['task'], plan['formal'], trained['formal'], trained['plan_sha256'],
        trained['heldout_evaluations'], trained['author_test_evaluations']) != ('m-owodb', 2, False, False, args.plan_sha256, 0, 0):
        raise ValueError('Evaluation requires both completed fit-only checkpoints from the registered plan')
    geometry_scope = prepare_geometry(args, trained) if args.geometry_plan else None
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != trained['extension_sha256']:
        raise ValueError('Use the registered repository CUDA extension')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not gpu.startswith('GPU-') or ',' in gpu or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Use one verified idle RTX 3090 by UUID')
    if torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090':
        raise ValueError('Unexpected scoring device')
    manifest = checked(**plan['data_manifest'])
    if manifest['evaluation']['ap_mode'] != 'integral' or manifest['evaluation']['iou_threshold'] != .50:
        raise ValueError('Expected the M-OWODB author metric')
    image_root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
    previous, current = (manifest['stages'][stage]['classes'] for stage in range(2))
    known = manifest['stages'][1]['active_classes']
    cohorts = {}
    scoring_folds = fresh_scoring_folds(args, plan, trained) if args.fresh_plan else plan['scoring_folds']
    for tag, fold in scoring_folds.items():
        payload = checked(fold['path'], fold['sha256'])
        sources = fold['sources_and_fingerprints']
        if len(payload['images']) != 192 or {row['owod_source_id'] for row in payload['images']} != set(sources):
            raise ValueError(f'Changed scoring fold: {tag}')
        if any(file_sha256(image_root / row['file_name']) != sources[row['owod_source_id']] for row in payload['images']):
            raise ValueError(f'Changed scoring image bytes: {tag}')
        spec = dict(manifest['evaluation'], image_source_ids=[row['owod_source_id'] for row in payload['images']],
                    known_only_screening=True)
        cohorts[tag] = (fold['path'], spec)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        destination = args.output / 'comparison.json'
        if destination.exists():
            raise FileExistsError(destination)
        reports, observations, geometry_panels, forwards = {}, {}, {}, 0
        phases = [('increment', 5)]
        if geometry_scope is None:
            phases.append(('finetune', 2))
        for phase, last_epoch in phases:
            ref = trained['endpoints'][phase]
            path = Path(ref['checkpoint'])
            if ref['epoch'] != last_epoch or not path.is_file() or file_sha256(path) != ref['sha256']:
                raise ValueError(f'Changed frozen endpoint: {phase}')
            model, _ = load_detector(None, path, device)
            for tag, (annotation, specification) in cohorts.items():
                dataset, loader = make_loader(image_root, annotation, 1, 2)
                rows = {}
                observer = observe_current(dataset.coco, known, set(current), rows)
                if geometry_scope is not None:
                    entries, miss_counts = geometry_scope
                    entry = entries[tag]
                    old = checked(entry['path'], entry['sha256'])['current_targets']
                    fixed = {key for key, row in old.items() if not row['geometry_retained'] and not row['typed_top50']}
                    if len(fixed) != miss_counts[tag]['sizes']['all']['buckets']['no_final_geometry']:
                        raise ValueError(f'Changed fixed geometry miss bucket: {tag}')
                    geometry_rows = {}
                    observer = observe_geometry(model, dataset.coco, fixed, observer, geometry_rows)
                result = evaluate_views(model, loader, dataset.coco, {'native': (known, 'focal', 50)},
                                        specification, previous, current, device, print_freq=64,
                                        rank_observer=observer)
                report = args.output / f'{phase}-{tag}.json'
                if geometry_scope is not None:
                    if (result['native']['metrics'] != entry['metrics'] or {str(key) for key in rows} != old.keys()
                            or geometry_rows.keys() != fixed or any(
                                (row['geometry_retained'], row['typed_top50']) != (
                                    old[str(key)]['geometry_retained'], old[str(key)]['typed_top50']) for key, row in rows.items())):
                        raise ValueError(f'Changed archived native metrics or target identity: {tag}')
                    counts = stage_counts(geometry_rows)
                    write_json(report, dict(metrics=entry['metrics'], sizes=counts, targets=geometry_rows))
                    geometry_panels[tag] = dict(path=str(report), sha256=file_sha256(report), sizes=counts,
                                                metrics=entry['metrics'])
                    forwards += len(dataset)
                    continue
                write_json(report, dict(metrics=result['native']['metrics'], composition=result['native']['composition'],
                                        current_targets=rows, detector_checkpoint_sha256=ref['sha256']))
                observations[phase, tag] = rows
                reports.setdefault(phase, {})[tag] = dict(path=str(report), sha256=file_sha256(report),
                                                         metrics=result['native']['metrics'])
                forwards += len(dataset)
            del model
        if geometry_scope is not None:
            if forwards != 384:
                raise ValueError('Unexpected frozen geometry forward count')
            totals = [row['sizes']['all'] for row in geometry_panels.values()]
            directions = []
            if all(5 * row['dense'] >= 3 * row['targets'] for row in totals):
                directions.append('selection_or_decoder')
            elif all(5 * row['dense'] <= 2 * row['targets'] for row in totals):
                directions.append('dense_geometry')
            write_json(destination, dict(state='complete', formal=False, optimizer_updates=0, detector_forwards=forwards,
                                         geometry_plan_sha256=args.geometry_plan_sha256, plan_sha256=args.plan_sha256,
                                         training_receipt_sha256=args.training_receipt_sha256, panels=geometry_panels,
                                         qualifying_directions=directions))
            return
        folds = {tag: analysis(observations['increment', tag], observations['finetune', tag]) for tag in cohorts}
        if forwards != 768:
            raise ValueError('Unexpected prospective scoring forward count')
        write_json(destination, dict(formal=False, optimizer_updates=0, detector_forwards=forwards,
                                     plan_sha256=args.plan_sha256, training_receipt_sha256=args.training_receipt_sha256,
                                     reports=reports, folds=folds, gate_passed=all(row['gate_passed'] for row in folds.values()),
                                     **({'fresh_plan_sha256': args.fresh_plan_sha256} if args.fresh_plan else {})))


if __name__ == '__main__':
    main()
