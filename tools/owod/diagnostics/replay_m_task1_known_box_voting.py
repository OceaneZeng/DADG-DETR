"""Pair a known-box geometry change on archived M Task 1 locked-refill outputs."""

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path

from filelock import FileLock
from pycocotools.coco import COCO
import torch

from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.protocol import file_sha256, read_json, stage_files
from tools.owod.screening_data import write_json
from util.box_ops import box_iou


METRICS = ('current_ap50', 'known_ap50', 'u_recall', 'unknown_precision', 'unknown_predictions', 'unknown_gt',
           'wi', 'a_ose', 'h_score')
UNKNOWN_METRICS = ('u_recall', 'unknown_precision', 'unknown_predictions', 'unknown_gt')


def pinned(entry):
    path = Path(entry['path'])
    if file_sha256(path) != entry['sha256']:
        raise ValueError(f'Sealed input changed: {path}')
    return path


def vote_known_boxes(prediction, min_iou):
    boxes, labels, scores = (prediction[key] for key in ('boxes', 'labels', 'scores'))
    voted = boxes.clone()
    for category in labels.unique().tolist():
        if category == 91:
            continue
        same = (labels == category).nonzero(as_tuple=True)[0]
        if len(same) < 2:
            continue
        ranked = same[scores[same].argsort(descending=True, stable=True)]
        group_boxes = boxes[ranked]
        overlap = box_iou(group_boxes, group_boxes)[0]
        available = torch.ones(len(ranked), dtype=torch.bool)
        for leader, index in enumerate(ranked):
            if not available[leader]:
                continue
            voters = available & (overlap[leader] > min_iou)
            voters[leader] = True
            available[voters] = False
            if voters.sum() < 2:
                continue
            weights = scores[ranked[voters]]
            if weights.sum() > 0:
                offsets = group_boxes[voters] - boxes[index]
                voted[index] = boxes[index] + (weights[:, None] * offsets).sum(0) / weights.sum()
    return {**prediction, 'boxes': voted}


def score_fold(fold, panel, visible, specification, archived, min_iou):
    annotation = pinned(panel['annotation'])
    coco = COCO(str(annotation))
    images = list(coco.imgs.values())
    sequence = [row['owod_source_id'] for row in images]
    if len(images) != 192 or set(sequence) != set(panel['source_bytes']):
        raise ValueError(f'Pane no longer contains the sealed 192 sources: {fold}')
    spec = dict(specification, test_split='sealed_m_task1_iou_quality_refill', duplicate_test_entries=0,
                image_source_ids=sequence)
    predictions = torch.load(pinned(panel['predictions']), map_location='cpu', weights_only=True)
    baseline = predictions['candidate']  # The frozen representative-refill output, after native Top-50.
    if set(baseline) != set(coco.imgs) or any(len(row['labels']) != 50 for row in baseline.values()):
        raise ValueError(f'Changed locked prediction set on {fold}')
    original = evaluate_author_benchmark(baseline, coco, visible, [], visible, spec, include_current_stats=True,
                                         include_matched_ids=True)
    if any(not math.isclose(original[key], archived[key], rel_tol=0, abs_tol=1e-12) for key in METRICS):
        raise ValueError(f'The cached locked-refill control does not reproduce its metrics on {fold}')

    candidate = {}
    changed_boxes = Counter()
    changed_images = 0
    for image_id, row in baseline.items():
        voted = vote_known_boxes(row, min_iou)
        unknown = row['labels'] == 91
        if (not torch.equal(row['labels'], voted['labels'])
                or not torch.equal(row['scores'], voted['scores'])
                or not torch.equal(row['boxes'][unknown], voted['boxes'][unknown])):
            raise ValueError(f'Scoring identities or locked unknowns changed on {fold}/{image_id}')
        moved = (row['boxes'] != voted['boxes']).any(dim=1)
        changed_boxes.update(row['labels'][moved].tolist())
        changed_images += bool(moved.any())
        candidate[image_id] = voted
    adjusted = evaluate_author_benchmark(candidate, coco, visible, [], visible, spec, include_current_stats=True,
                                         include_matched_ids=True)
    matched = 'matched_annotation_ids'
    if (any(original[key] != adjusted[key] for key in UNKNOWN_METRICS)
            or original[matched][-1] != adjusted[matched][-1]):
        raise ValueError(f'Unknown assignments did not reproduce on {fold}')
    gains, losses = {}, {}
    for category in visible:
        before, after = set(original[matched][category]), set(adjusted[matched][category])
        if before != after:
            gains[category], losses[category] = sorted(after - before), sorted(before - after)
    torch.save(candidate, panel['output'])
    return dict(control={key: original[key] for key in METRICS}, voted={key: adjusted[key] for key in METRICS},
                delta={key: adjusted[key] - original[key] for key in METRICS},
                per_class_ap50_delta={category: adjusted['current_class_stats'][category]['ap50']
                                     - original['current_class_stats'][category]['ap50'] for category in visible},
                known_match_gains=gains, known_match_losses=losses, changed_boxes=dict(changed_boxes),
                changed_images=changed_images, locked_unknown_exact=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(pinned(dict(path=args.plan, sha256=args.plan_sha256)))
    manifest, _ = stage_files(pinned(plan['manifest']), 0)
    reference = read_json(pinned(plan['locked_refill_comparison']))
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or (reference['protocol'], reference['task'], reference['formal']) != ('m-owodb', 1, False)
            or set(plan['folds']) != {'visible_even', 'visible_odd'}):
        raise ValueError('Use the fixed M Task 1 proxy evaluation')
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / 'comparison.json'
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if result_path.exists():
            raise FileExistsError(result_path)
        folds = {}
        for fold, entry in plan['folds'].items():
            panel = dict(reference['panels'][fold], predictions=entry['predictions'],
                         output=args.output / f'{fold}-voted.pt')
            folds[fold] = score_fold(fold, panel, entry['visible'], manifest['evaluation'],
                                     reference['scores'][fold]['control']['candidate'], plan['min_same_class_iou'])
        passed = all(report['delta']['known_ap50'] >= plan['min_ap50_gain']
                     and report['locked_unknown_exact'] for report in folds.values())
        write_json(result_path, dict(state='complete', protocol='m-owodb', task=1, formal=False, proxy_only=True,
                                    model_forwards=0, optimizer_updates=0, plan_sha256=args.plan_sha256,
                                    passed=passed, folds=folds))


if __name__ == '__main__':
    main()
