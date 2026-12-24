"""Paired, read-only S Task 2 FT distillation coverage on sealed training memory."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'models/ops')]

import torch

from engine import teacher_prediction
from main import load_local_checkpoint
from models.graph_local.distillation import select_distillation_queries
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector, set_seed
from tools.owod.protocol import file_sha256, read_json
from util.box_ops import box_cxcywh_to_xyxy, box_iou


ARMS = {'frozen': 'decoder-bbox', 'unfreeze': 'decoder-bbox-increment-encoder'}
CUTS = {'baseline': 0.3, 'relaxed': 0.2}
TOPK = 20
IMAGES = 1645
BATCHES = 823


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(item):
    path = Path(item['path'])
    require(file_sha256(path) == item['sha256'], f'Input hash mismatch: {path}')
    return path


def check_fields(actual, expected, context):
    for key, value in expected.items():
        require(actual.get(key) == value, f'{context}: unexpected {key}={actual.get(key)!r}')


def inputs(plan):
    """Verify every input before loading any teacher onto the GPU."""
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

    check_fields(plan, dict(seed=42, batch_size=2, images=IMAGES, batches=BATCHES,
                            thresholds=CUTS, topk=TOPK, temperature=1., iou=0.5,
                            author_test_evaluations=0, optimizer_updates=0,
                            commit=git('rev-parse', 'HEAD'), training_commit=git('rev-parse', 'HEAD^')),
                 'plan')
    require(not git('status', '--porcelain', '--untracked-files=no') and
            git('diff', '--name-only', 'HEAD^', 'HEAD') == Path(__file__).resolve().relative_to(ROOT).as_posix(),
            'Expected the isolated single-file probe commit')
    manifest = read_json(checked_file(plan['manifest']))
    seal_path = checked_file(plan['seal'])
    seal = read_json(seal_path)
    spec = seal['protocols']['s-owodb']
    subset_path = checked_file(plan['subset'])
    subset = read_json(subset_path)
    memory = checked_file(plan['memory'])
    require(subset_path == seal_path.parent / spec['path'] and file_sha256(subset_path) == spec['sha256']
            and memory == subset_path.parent / subset['files']['train']
            and subset['sha256']['train'] == plan['memory']['sha256']
            and subset['parent_manifest_sha256'] == plan['manifest']['sha256'], 'Seal linkage mismatch')
    check_fields(manifest, dict(schema_version=3, protocol='s-owodb'), 'manifest')
    check_fields(subset, dict(protocol='s-owodb', stage=1, seed=42, formal=False,
                               author_test_evaluations=0), 'subset')
    previous, current = manifest['evaluation']['task_class_ids'][:2]
    require(len(previous) == 19 and len(current) == 21 and current == plan['source_ids'], 'Class order')
    common = dict(owod_protocol='s-owodb', owod_stage=1, seed=42, batch_size=2,
                  owod_manifest_sha256=plan['manifest']['sha256'], owod_discovery=True,
                  owod_current_class_ids=current, owod_known_class_ids=previous + current,
                  graph_routed_adapter=True, paper_comparable_protocol=False,
                  l2_confirm_seal_sha256=plan['seal']['sha256'], l2_confirm_subset_sha256=spec['sha256'])
    teachers = {}
    for arm, localization in ARMS.items():
        record = plan['teachers'][arm]
        path = checked_file(record['checkpoint'])
        config = read_json(checked_file(record['finetune_config']))
        check_fields(config, dict(**common, graph_localization=localization, owod_phase='finetune',
                                  pretrained=str(path), train_ann=str(memory), owod_image_root=plan['image_root'],
                                  old_class_distillation=True, distill_old_class_ids=current,
                                  distill_score_threshold=CUTS['baseline'], distill_max_queries=TOPK,
                                  screen_annotated_distill=False, disable_finetune_pseudo_unknown=True), arm)
        payload = load_local_checkpoint(path)
        saved = payload['args']
        require(payload['epoch'] == 9, 'Expected epoch 9')
        check_fields(vars(saved), dict(**common, graph_localization=localization,
                                       owod_phase='increment', epochs=10), arm)
        teachers[arm] = (saved, path)
        del payload
    dataset, loader = make_loader(plan['image_root'], memory, 2, workers=2, shuffle=False, seed=42)
    images = dataset.coco.dataset['images']
    ids = {image['owod_source_id'] for image in images}
    require(len(ids) == len(images) == len(dataset) == IMAGES and len(loader) == BATCHES
            and ids.isdisjoint(subset['heldout_source_ids']), 'Memory identity or size mismatch')
    for image in images:
        name = image['file_name']
        require(name == f"train2017/{image['owod_source_id']}.jpg" and
                (Path(plan['image_root']) / name).is_file(), f'Invalid training image {name}')
    labels = Counter(a['category_id'] for a in dataset.coco.dataset['annotations'])
    require(set(labels) == set(previous + current), 'Unexpected memory classes')
    return teachers, loader, {k: labels[k] for k in current}


def match(order, eligible, overlaps):
    """Greedy score order, maximum IoU among unmatched same-class GT, ties by index."""
    hits = set()
    for query in order:
        if eligible[query]:
            for index in overlaps[query]:
                if index not in hits:
                    hits.add(index)
                    break
    return hits


def image_counts(target, boxes, scores, labels, masks, current):
    """All coordinates are normalized cxcywh, relative to the unpadded image."""
    keep = torch.isin(target['labels'], current)
    gt = target['labels'][keep].tolist()
    truth = target['boxes'][keep]
    require(torch.isfinite(truth).all() and ((truth >= 0) & (truth <= 1)).all()
            and (truth[:, 2:] > 0).all(), 'Invalid transformed GT boxes')
    iou = box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(truth))[0]
    require(torch.isfinite(iou).all(), 'Invalid overlaps')
    order = scores.argsort(descending=True, stable=True).tolist()
    labels = labels.tolist()
    overlaps = [[] for _ in labels]
    localized, classified = set(), set()
    for q, g in (iou >= .5).nonzero().tolist():
        localized.add(g)
        if labels[q] == gt[g]:
            classified.add(g)
            overlaps[q].append(g)
    for q in order:
        overlaps[q].sort(key=lambda g: -float(iou[q, g]))

    rows = {key: Counter() for key in set(gt + labels)}
    for label in gt:
        rows[label]['gt'] += 1
    # Compare against tensor thresholds before converting to Python floats.
    above = {name: (scores >= cut).tolist() for name, cut in CUTS.items()}
    hits, uncapped = {}, {}
    for name in CUTS:
        selected = masks[name].tolist()
        hits[name] = match(order, selected, overlaps)
        uncapped[name] = match(order, above[name], overlaps)
        for g in hits[name]:
            rows[gt[g]][name + '_hits'] += 1
        for g in uncapped[name]:
            rows[gt[g]][name + '_uncapped_hits'] += 1
        for q in order:
            if above[name][q]:
                key = name + ('_selected' if selected[q] else '_truncated')
                rows[labels[q]][key] += 1
                rows[labels[q]][key + ('_correct' if overlaps[q] else '_wrong')] += 1
    for q in order:
        band = ('ge_03' if above['baseline'][q] else
                '02_to_03' if above['relaxed'][q] else 'lt_02')
        rows[labels[q]][band + ('_correct' if overlaps[q] else '_wrong')] += 1

    require(hits['baseline'] <= hits['relaxed'], 'Top-K tie changed baseline matches')
    all_hits = match(order, [True] * len(labels), overlaps)
    for g, label in enumerate(gt):
        if g in hits['baseline']:
            continue
        row = rows[label]
        row['missed'] += 1
        if g in hits['relaxed']:
            row['recovered'] += 1
        elif g in uncapped['relaxed']:
            row['cap_loss'] += 1
            row['cap_ge_03' if g in uncapped['baseline'] else 'cap_02_to_03'] += 1
        else:
            row['remaining'] += 1
            if g not in localized:
                row['no_box'] += 1
            elif g not in classified:
                row['wrong_class'] += 1
            elif g not in all_hits:
                row['match_conflict'] += 1
            else:
                row['below_02'] += 1
    total = Counter()
    for row in rows.values():
        total.update(row)
    rows['all'] = total
    return rows


def accumulator(current):
    fields = ['gt', 'gt_images', 'missed', 'recovered', 'cap_loss', 'remaining', 'cap_ge_03',
              'cap_02_to_03', 'no_box', 'wrong_class', 'match_conflict', 'below_02']
    for name in CUTS:
        fields.extend(name + '_' + key for key in (
            'hits', 'uncapped_hits', 'empty_images', 'empty_batches', 'gt_images_no_hit',
            'selected', 'selected_correct', 'selected_wrong', 'truncated', 'truncated_correct', 'truncated_wrong'))
    fields.extend(band + '_' + key for band in ('ge_03', '02_to_03', 'lt_02') for key in ('correct', 'wrong'))
    return {k: Counter(dict.fromkeys(fields, 0)) for k in ['all', *current]}


def add_batch(stats, outputs, targets, current):
    logits, boxes = outputs['pred_logits'], outputs['pred_boxes']
    require(torch.isfinite(logits).all() and torch.isfinite(boxes).all() and
            ((boxes >= 0) & (boxes <= 1)).all(), 'Invalid teacher output')
    ids = current.to(logits.device)
    # Native distillation uses the default temperature 1.0 and sorted source IDs.
    scores, index = logits[..., ids].sigmoid().max(-1)
    masks = {k: select_distillation_queries(scores, v, TOPK).cpu() for k, v in CUTS.items()}
    boxes, scores, labels = boxes.cpu(), scores.cpu(), ids[index].cpu()
    require(len(targets) == len(scores) == len(boxes), 'Output batch mismatch')
    batch = [image_counts(target, boxes[i], scores[i], labels[i],
                          {k: mask[i] for k, mask in masks.items()}, current)
             for i, target in enumerate(targets)]
    for key, counts in stats.items():
        rows = [image.get(key, Counter()) for image in batch]
        for row in rows:
            counts.update(row)
            counts['gt_images'] += int(row['gt'] > 0)
        for name in CUTS:
            empty = sum(not row[name + '_selected'] for row in rows)
            counts[name + '_empty_images'] += empty
            counts[name + '_empty_batches'] += int(empty == len(rows))
            counts[name + '_gt_images_no_hit'] += sum(row['gt'] > 0 and not row[name + '_hits'] for row in rows)


def summarize(stats, expected):
    for key, row in stats.items():
        require(row['gt'] == (sum(expected.values()) if key == 'all' else expected[key]) and
                row['gt'] == row['baseline_hits'] + row['missed'] and
                row['relaxed_hits'] == row['baseline_hits'] + row['recovered'] and
                row['missed'] == row['recovered'] + row['cap_loss'] + row['remaining'] and
                row['remaining'] == sum(row[k] for k in ('no_box', 'wrong_class', 'match_conflict', 'below_02')),
                f'Coverage accounting failed for {key}')
        for name in CUTS:
            num = row[name + '_selected'] + row[name + '_truncated']
            row[name + '_truncated_fraction'] = row[name + '_truncated'] / num if num else None
            row[name + '_empty_batch_fraction'] = row[name + '_empty_batches'] / BATCHES
            row[name + '_gt_image_miss_fraction'] = row[name + '_gt_images_no_hit'] / row['gt_images']
    total = stats['all']
    recovered_classes = [k for k in expected if stats[k]['recovered']]
    return dict(counts=stats, recovered_classes=recovered_classes,
                recovery_fraction=total['recovered'] / total['missed'] if total['missed'] else None)


@torch.no_grad()
def replay(teachers, loader, expected):
    device = torch.device('cuda')
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 3090',
            'Expected a single UUID-bound RTX 3090')
    models = {}
    for arm, (saved, path) in teachers.items():
        model, _ = load_detector(saved, path, device)
        models[arm] = model.eval().requires_grad_(False)
    current = torch.tensor(sorted(expected))
    counts = {arm: accumulator(expected) for arm in models}
    seen = []
    start = time.monotonic()
    for step, (samples, targets) in enumerate(loader, 1):
        require(len(targets) == (1 if step == BATCHES else 2), 'Unexpected batch size')
        for target in targets:
            image_id = int(target['image_id'].item())
            image = loader.dataset.coco.imgs[image_id]
            require(image_id == loader.dataset.ids[len(seen)] and
                    target['orig_size'].tolist() == [image['height'], image['width']], 'Image identity or size')
            seen.append(image_id)
        samples = samples.to(device)
        for arm, model in models.items():
            output = teacher_prediction(model, samples, 'distillation')
            add_batch(counts[arm], output, targets, current)
        if step == 1 or step % 50 == 0 or step == BATCHES:
            print(f'Inference {step}/{BATCHES} batches, paired images {len(seen)}, elapsed {time.monotonic()-start:.1f}s',
                  flush=True)
    require(len(set(seen)) == len(seen) == IMAGES and step == BATCHES, 'Incomplete paired pass')
    return dict(images=len(seen), batches_per_teacher=step, last_batch_size=len(targets),
                ordered_ids_sha256=hashlib.sha256(json.dumps(seen).encode()).hexdigest(),
                arms={arm: summarize(stats, expected) for arm, stats in counts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs', action='store_true', help='Validate inputs on CPU, no teacher forward')
    mode.add_argument('--output', type=Path, help='Write a new paired GPU result')
    args = parser.parse_args()
    require(file_sha256(args.plan) == args.sha256, 'Plan changed')
    plan = read_json(args.plan)
    teachers, loader, expected = inputs(plan)
    if args.check_inputs:
        print(json.dumps(dict(verified=True, plan_sha256=args.sha256, current_gt=expected,
                              images=len(loader.dataset), batches=len(loader), arms=list(teachers))))
        return
    require(not args.output.exists() and os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-'),
            'Need fresh output and UUID binding')
    set_seed(42)
    result = replay(teachers, loader, expected)
    result.update(run_id=plan['run_id'], commit=plan['commit'], plan_sha256=args.sha256,
                  optimizer_updates=0, author_test_evaluations=0, formal=False,
                  scope='Deterministic training memory, no augmentation or shuffling. Not training batch statistics.',
                  matching='Candidate correctness allows duplicate queries. Hits use greedy unique same-class GT.',
                  decomposition='Baseline misses: recovered at 0.2 with cap, lost to cap at 0.2, remaining.')
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    temporary.replace(args.output)
    print(f'Completed {args.output} sha256={file_sha256(args.output)}')


if __name__ == '__main__':
    main()
