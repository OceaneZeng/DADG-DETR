"""Attribute the archived S Task 1 mixed-panel ranking result without model forwards."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
import torch

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256
from tools.owod.screening_data import write_json


def image_role(annotations, known):
    labels = {ann['category_id'] in known for ann in annotations}
    if labels == {True, False}:
        return 'mixed'
    return 'visible_only' if labels == {True} else 'proxy_only'


def strata(annotations, ids):
    counts = Counter()
    for ann_id in ids:
        ann = annotations[ann_id]
        width, height = ann['bbox'][2:]
        area = width * height
        size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
        counts[f"{ann['category_id']}/{size}"] += 1
    return dict(counts)


def rank_unknown(predictions, images, coco, known, evaluation):
    score_order = evaluation.get('diagnostic_score_order', 'author')
    iou_gate = evaluation['iou_threshold']
    items = []
    for image in images:
        annotations = coco.imgToAnns[image]
        proxies = [ann for ann in annotations if ann['category_id'] not in known]
        known_boxes = [ann['voc_bbox'] for ann in annotations if ann['category_id'] in known and not ann.get('difficult')]
        proxy_boxes = [ann['voc_bbox'] for ann in proxies]
        row = predictions[image]
        unknown = row['labels'] == 91
        for score, box in zip(row['scores'][unknown].tolist(), row['boxes'][unknown].tolist()):
            voc_box = voc_prediction_box(box)
            box_array = np.asarray(voc_box)
            iou = overlaps(box_array, proxy_boxes)
            best = int(iou.argmax()) if len(iou) else -1
            proxy = proxies[best] if best >= 0 and iou[best] > iou_gate else None
            known_iou = overlaps(box_array, known_boxes)
            if proxy is not None:
                reason = 'difficult_proxy' if proxy.get('difficult') else 'eligible_proxy'
            elif len(known_iou) and known_iou.max() > iou_gate:
                reason = 'visible_only_match'
            elif best >= 0 and iou[best] >= .10:
                reason = 'partial_proxy_overlap'
            else:
                reason = 'no_close_released_target'
            confidence = score if score_order == 'stable_raw' else float(f'{score:.3f}')
            items.append((confidence, image, (score, *box), voc_box, reason, proxy))
    order = np.argsort(-np.asarray([item[0] for item in items]), kind='quicksort' if score_order == 'author' else 'stable')
    by_image, matched, duplicates = defaultdict(list), set(), 0
    for index in order:
        _, image, identity, box, reason, proxy = items[index]
        ann_id = proxy['id'] if proxy is not None else None
        if reason == 'eligible_proxy':
            if ann_id in matched:
                reason = 'duplicate_proxy'
                duplicates += 1
            else:
                reason = 'first_proxy_match'
                matched.add(ann_id)
        by_image[image].append((identity, box, reason, ann_id))
    return by_image, matched, duplicates


def changed_outputs(rows, other_rows, other_matches, coco, known):
    total, by_role = Counter(), defaultdict(Counter)
    for image, items in rows.items():
        remaining = Counter(item[0] for item in other_rows[image])
        role = image_role(coco.imgToAnns[image], known)
        for identity, _, reason, ann_id in items:
            if remaining[identity]:
                remaining[identity] -= 1
                continue
            if reason == 'first_proxy_match':
                reason = 'already_matched_in_other_arm' if ann_id in other_matches else 'distinct_proxy_match'
            total[reason] += 1
            by_role[role][reason] += 1
    return dict(total=dict(total), by_image_role={role: dict(counts) for role, counts in by_role.items()})


def attribute_fold(fold, fold_report, evaluation, known, cohort, prediction):
    if file_sha256(Path(prediction['path'])) != prediction['sha256']:
        raise ValueError(f'Archived predictions changed on {fold}')
    fixed = torch.load(prediction['path'], map_location='cpu', weights_only=True)
    data = checked(cohort['path'], cohort['sha256'])
    if [row['owod_source_id'] for row in data['images']] != cohort['source_ids']:
        raise ValueError(f'Changed sealed image order for {fold}')
    coco = COCO()
    coco.dataset = data
    coco.createIndex()
    images = cohort['image_ids']
    if set(images) != set(coco.imgs) or any(set(rows) != set(images) for rows in fixed.values()):
        raise ValueError(f'Incomplete archived fold {fold}')
    evaluation = dict(evaluation, image_source_ids=cohort['source_ids'], test_split='sealed_s_task1_mixed_training_source',
                      duplicate_test_entries=0)
    arm_rows = {}
    for arm, predictions in fixed.items():
        metrics = evaluate_author_benchmark(predictions, coco, known, [], known, evaluation,
                                            include_current_stats=True, include_matched_ids=True)
        if json.loads(json.dumps(metrics)) != fold_report['metrics'][arm]:
            raise ValueError(f'Archived evaluation did not reproduce for {fold}/{arm}')
        rows, matched, duplicates = rank_unknown(predictions, images, coco, set(known), evaluation)
        if matched != set(metrics['matched_annotation_ids'][-1]) or duplicates != fold_report['duplicates'][arm]:
            raise ValueError(f'Match identities or duplicate count changed for {fold}/{arm}')
        arm_rows[arm] = rows, matched
    original, before = arm_rows['native']
    candidate, after = arm_rows['candidate']
    gained, lost = after - before, before - after
    if gained != set(fold_report['gained']) or lost != set(fold_report['lost']):
        raise ValueError(f'Archived target turnover changed for {fold}')
    for image in images:
        native, changed = fixed['native'][image], fixed['candidate'][image]
        visible = native['labels'] != 91
        if (not torch.equal(native['labels'], changed['labels'])
                or any(not torch.equal(native[key][visible], changed[key][visible]) for key in ('scores', 'boxes'))):
            raise ValueError(f'Known scores or the unknown quota changed on {fold}/{image}')
    losses = Counter()
    for ann_id in lost:
        ann = coco.anns[ann_id]
        boxes = [item[1] for item in candidate[ann['image_id']]]
        remaining = overlaps(np.asarray(ann['voc_bbox']), boxes)
        cause = ('candidate_box_prefers_other_proxy' if len(remaining) and remaining.max() > evaluation['iou_threshold']
                 else 'no_remaining_candidate_box_above_threshold')
        losses[cause] += 1
    return dict(images=len(images), reproduced=True, native_matches=len(before), candidate_matches=len(after),
                duplicates=fold_report['duplicates'], added=changed_outputs(candidate, original, before, coco, set(known)),
                removed=changed_outputs(original, candidate, after, coco, set(known)),
                gained_by_category_size=strata(coco.anns, gained), lost_by_category_size=strata(coco.anns, lost),
                lost_geometry=dict(losses), mixed_images=cohort['mixed_images'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    budget = plan['budget']
    if (plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'], budget['optimizer_updates']) != (
            's-owodb', 1, False, 0, 0):
        raise ValueError('Expected the registered CPU attribution only')
    if args.output.exists():
        raise FileExistsError(args.output)
    replay = checked(**plan['replay_plan'])
    seal, report = checked(**plan['seal']), checked(**plan['report'])
    if (replay['seal'] != plan['seal'] or report['plan_sha256'] != plan['replay_plan']['sha256']
            or not seal['byte_sealed'] or report['state'] != 'complete' or report['passed']):
        raise ValueError('Expected the fixed archived diagnostic endpoint')
    result = {}
    for fold, item in plan['predictions'].items():
        settings = checked(**replay['folds'][fold]['settings'])
        result[fold] = attribute_fold(fold, report['folds'][fold], settings['owod_evaluation'],
                                      settings['owod_known_class_ids'], seal['folds'][fold], item)
        print(f'Finished attribution for {fold}', flush=True)
    write_json(args.output, dict(state='complete', formal=False, plan_sha256=args.plan_sha256,
                                 model_forwards=0, optimizer_updates=0, folds=result))


if __name__ == '__main__':
    main()
