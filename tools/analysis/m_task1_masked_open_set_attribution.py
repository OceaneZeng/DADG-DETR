"""Attribute paired M Task 1 proxy misses using the already emitted native Top-50."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from pycocotools.coco import COCO
import torch

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256
from tools.owod.screening_data import write_json


def prediction_roles(data, predictions, known):
    targets, totals = {}, Counter()
    for image_id, record in data.imgToAnns.items():
        categories = {ann['category_id'] for ann in record}
        if not categories or (categories & known and categories - known):
            raise ValueError(f'Unexpected mixed or empty visible/proxy role: {image_id}')
        role = 'visible' if categories <= known else 'proxy'
        labels = predictions[image_id]['labels'].numpy()
        boxes = np.asarray([voc_prediction_box(box) for box in predictions[image_id]['boxes'].tolist()])
        unknown = labels == 91
        totals[f'{role}_images'] += 1
        totals[f'{role}_unknown_rows'] += int(unknown.sum())
        for ann in record:
            if role != 'proxy' or ann.get('difficult', 0):
                continue
            hit = overlaps(np.asarray(ann['voc_bbox']), boxes) > .5
            targets[ann['id']] = dict(unknown_hit=bool((hit & unknown).any()), known_hit=bool((hit & ~unknown).any()))
    return targets, dict(totals)


def outcome(row):
    if row['unknown_hit']:
        return 'emitted_unknown_box_available'
    if row['known_hit']:
        return 'only_emitted_known_box_available'
    return 'no_emitted_box_at_iou50'


def audit(plan):
    manifest = checked(**plan['manifest'])
    fit = checked(**plan['fit_plan'])
    holdout = plan['holdout']
    payload = checked(**holdout)
    if (manifest['protocol'], manifest['schema_version'], fit['protocol'], fit['task'], fit['formal'],
            manifest['evaluation']['ap_mode'], manifest['evaluation']['iou_threshold']) != (
            'm-owodb', 3, 'm-owodb', 1, False, 'integral', .50) or fit['manifest']['sha256'] != plan['manifest']['sha256']:
        raise ValueError('Changed M Task 1 protocol or paired fit')
    known = fit['masks'][plan['fold']]
    data = COCO(holdout['path'])
    sources = [image['owod_source_id'] for image in payload['images']]
    endpoints = fit['endpoints']
    expected_sources = endpoints['visible_eval_images_per_fold'] + endpoints['proxy_eval_images_per_fold']
    if (len(sources) != expected_sources or len(set(sources)) != len(sources)
            or not set(sources) <= set(manifest['splits']['t1_train'])
            or set(sources).intersection(manifest['evaluation']['image_source_ids'])
            or set(data.cats) != set(manifest['stages'][0]['classes'])):
        raise ValueError('Changed sealed released training-source holdout')
    spec = dict(manifest['evaluation'], test_split='sealed_m_task1_masked_released_training_sources',
                duplicate_test_entries=0, image_source_ids=sources)
    candidate_arm = plan.get('candidate_arm', 'iou_quality')
    if candidate_arm not in ('iou_quality', 'final_giou'):
        raise ValueError('Unknown paired M Task 1 attribution arm')
    summary, lists = {}, {}
    for arm in ('control', candidate_arm):
        inputs = plan['arms'][arm]
        endpoint = checked(**inputs['endpoint'])
        identity = endpoint['identity']
        if (identity['plan_sha256'] != plan['fit_plan']['sha256'] or identity['fold'] != plan['fold']
                or identity['arm'] != arm or identity['initialization_sha256'] != plan['initialization_sha256']):
            raise ValueError(f'Changed paired endpoint: {arm}')
        prediction_file = inputs['predictions']
        if file_sha256(Path(prediction_file['path'])) != prediction_file['sha256']:
            raise ValueError(f'Changed native predictions: {arm}')
        predictions = torch.load(prediction_file['path'], map_location='cpu', weights_only=True)
        if any(len(row['labels']) != 50 for row in predictions.values()):
            raise ValueError('Expected the archived native joint Top-50 per image')
        metrics = evaluate_author_benchmark(predictions, data, known, [], known, spec,
                                            include_current_stats=True, include_matched_ids=True)
        matched = set(metrics.pop('matched_annotation_ids')[-1])
        if json.loads(json.dumps(metrics)) != endpoint['metrics']:
            raise ValueError(f'Expected exact archived VOC metrics: {arm}')
        hits, totals = prediction_roles(data, predictions, set(known))
        if set(matched) - hits.keys() or len(hits) != int(metrics['unknown_gt']):
            raise ValueError('Changed proxy ground-truth identities')
        summary[arm] = dict(metrics=metrics, prediction_roles=totals, matched_proxy=len(matched))
        lists[arm] = matched, hits
    control, control_hits = lists['control']
    candidate, candidate_hits = lists[candidate_arm]
    if control_hits.keys() != candidate_hits.keys():
        raise ValueError('Changed paired released proxy identities')
    lost, gained = control - candidate, candidate - control
    return dict(arms=summary, proxy_matched_turnover=dict(lost=len(lost), gained=len(gained), retained=len(control & candidate),
                lost_candidate_outcome=dict(Counter(outcome(candidate_hits[key]) for key in lost)),
                gained_control_outcome=dict(Counter(outcome(control_hits[key]) for key in gained))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    if (plan['fold'] not in ('visible_even', 'visible_odd')
            or (plan['protocol'], plan['task'], plan['formal'], plan['optimization_updates'],
                plan['detector_forwards']) != ('m-owodb', 1, False, 0, 0)):
        raise ValueError('Expected the fixed M Task 1 archived-prediction diagnostic')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.parent / 'run.lock'), timeout=0):
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, dict(state='complete', formal=False, used_for_selection=False, detector_forwards=0,
                                     optimizer_updates=0, plan_sha256=args.plan_sha256, **audit(plan)))


if __name__ == '__main__':
    main()
