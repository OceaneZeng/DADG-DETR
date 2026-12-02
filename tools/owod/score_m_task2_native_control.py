"""Compare the two frozen native M Task 2 checkpoints on the registered panels."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median

from filelock import FileLock
import numpy as np
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.owod.diagnose_learning import evaluate_views, make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.probe_formal_top50_coverage import voc_boxes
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


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--training-receipt', type=Path, required=True)
    parser.add_argument('--training-receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    trained = checked(args.training_receipt, args.training_receipt_sha256)
    if (plan['protocol'], plan['task'], plan['formal'], trained['formal'], trained['plan_sha256'],
        trained['heldout_evaluations'], trained['author_test_evaluations']) != ('m-owodb', 2, False, False, args.plan_sha256, 0, 0):
        raise ValueError('Evaluation requires both completed fit-only checkpoints from the registered plan')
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
    for tag, fold in plan['scoring_folds'].items():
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
        reports, observations, forwards = {}, {}, 0
        for phase, last_epoch in (('increment', 5), ('finetune', 2)):
            ref = trained['endpoints'][phase]
            path = Path(ref['checkpoint'])
            if ref['epoch'] != last_epoch or not path.is_file() or file_sha256(path) != ref['sha256']:
                raise ValueError(f'Changed frozen endpoint: {phase}')
            model, _ = load_detector(None, path, device)
            for tag, (annotation, specification) in cohorts.items():
                dataset, loader = make_loader(image_root, annotation, 1, 2)
                rows = {}
                result = evaluate_views(model, loader, dataset.coco, {'native': (known, 'focal', 50)},
                                        specification, previous, current, device, print_freq=64,
                                        rank_observer=observe_current(dataset.coco, known, set(current), rows))
                report = args.output / f'{phase}-{tag}.json'
                write_json(report, dict(metrics=result['native']['metrics'], composition=result['native']['composition'],
                                        current_targets=rows, detector_checkpoint_sha256=ref['sha256']))
                observations[phase, tag] = rows
                reports.setdefault(phase, {})[tag] = dict(path=str(report), sha256=file_sha256(report),
                                                         metrics=result['native']['metrics'])
                forwards += len(dataset)
            del model
        folds = {tag: analysis(observations['increment', tag], observations['finetune', tag]) for tag in cohorts}
        if forwards != 768:
            raise ValueError('Unexpected prospective scoring forward count')
        write_json(destination, dict(formal=False, optimizer_updates=0, detector_forwards=forwards,
                                     plan_sha256=args.plan_sha256, training_receipt_sha256=args.training_receipt_sha256,
                                     reports=reports, folds=folds, gate_passed=all(row['gate_passed'] for row in folds.values())))


if __name__ == '__main__':
    main()
