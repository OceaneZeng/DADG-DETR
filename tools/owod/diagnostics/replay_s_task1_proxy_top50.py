"""Replay the two sealed S Task 1 terminal references from archived detections."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from pycocotools.coco import COCO

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256
from tools.owod.screening_data import write_json


def replay_fold(fold, bindings, manifest, plan):
    settings = checked(**bindings['settings'])
    expected = checked(**bindings['comparison'])
    path = Path(bindings['heldout']['path'])
    payload = checked(**bindings['heldout'])
    prediction_file = Path(bindings['predictions']['path'])
    if file_sha256(prediction_file) != bindings['predictions']['sha256']:
        raise ValueError(f'Changed prediction archive: {fold}')
    specification = settings['owod_evaluation']
    known = settings['owod_known_class_ids']
    released = set(manifest['stages'][0]['classes'])
    sources = [row['owod_source_id'] for row in payload['images']]
    if (not expected['passed'] or expected['formal'] or expected['fold'] != fold
            or expected['checkpoint_sha256'] != bindings['checkpoint']['sha256']
            or expected['args_sha256'] != bindings['settings']['sha256']
            or expected['plan_sha256'] != plan['fresh_reference_plan']['sha256']
            or specification['ap_mode'] != 'voc2007_11point' or specification['iou_threshold'] != .50
            or settings['owod_max_detections'] != 50 or settings['discovery_scoring'] != 'focal'
            or set(sources) != set(specification['image_source_ids']) or len(set(sources)) != 1024
            or not set(sources) <= set(manifest['splits']['t1_train'])
            or set(sources) & set(manifest['evaluation']['image_source_ids'])
            or {row['category_id'] for row in payload['annotations']} != released
            or not set(known) < released):
        raise ValueError(f'Changed reference or training-only evaluation identity: {fold}')
    coco = COCO(str(path))
    predictions = torch.load(prediction_file, map_location='cpu', weights_only=True)
    if set(predictions) != set(coco.imgs) or any(len(row['labels']) != 50 for row in predictions.values()):
        raise ValueError(f'Incomplete joint Top-50 predictions: {fold}')
    metrics = evaluate_author_benchmark(predictions, coco, known, [], known, specification)
    if set(metrics) != set(expected['metrics']) or any(
            not isclose(value, expected['metrics'][key], abs_tol=1e-10, rel_tol=0) for key, value in metrics.items()):
        raise ValueError(f'CPU predictions do not reproduce the fixed terminal metrics: {fold}')

    counts = {role: Counter() for role in ('visible', 'released_masked_proxy')}
    for image_id, prediction in predictions.items():
        labels = np.asarray(prediction['labels'])
        boxes = np.asarray([voc_prediction_box(row) for row in prediction['boxes'].tolist()])
        for ann in coco.imgToAnns[image_id]:
            if any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                continue
            category = ann['category_id']
            role = 'visible' if category in known else 'released_masked_proxy'
            required_label = category if role == 'visible' else 91
            spatial = overlaps(np.asarray(ann['voc_bbox']), boxes) > .50
            result = counts[role]
            result['ordinary_targets'] += 1
            if (spatial & (labels == required_label)).any():
                result['correctly_typed_emitted_geometry'] += 1
            elif spatial.any():
                result['emitted_geometry_different_label'] += 1
            else:
                result['no_emitted_geometry'] += 1
    return dict(images=len(sources), terminal_metrics=metrics, target_coverage={key: dict(value) for key, value in counts.items()},
                visible_classes=known, masked_released_classes=sorted(released - set(known))), set(sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    manifest = checked(**plan['manifest'])
    if (plan['protocol'], plan['task'], plan['formal'], manifest['schema_version'], manifest['protocol']) != (
            's-owodb', 1, False, 3, 's-owodb'):
        raise ValueError('Expected the sealed S Task 1 proxy replay')
    if set(plan['folds']) != {'visible_even', 'visible_odd'}:
        raise ValueError('Expected the two fixed complementary folds')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        path = args.output / 'replay.json'
        if path.exists():
            raise FileExistsError(path)
        all_sources, reports = set(), {}
        for tag, fold in plan['folds'].items():
            reports[tag], sources = replay_fold(tag, fold, manifest, plan)
            if all_sources & sources:
                raise ValueError('The two frozen evaluation folds overlap')
            all_sources.update(sources)
        write_json(path, dict(state='complete', plan_sha256=args.plan_sha256, formal=False, protocol='s-owodb', task=1,
                              images=len(all_sources), model_forwards=0, optimizer_updates=0, folds=reports))
        print(f'Archived CPU replay for {len(all_sources)} images: {path}', flush=True)


if __name__ == '__main__':
    main()
