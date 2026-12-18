"""Attribute paired M Task 1 proposal turnover through the frozen decoder."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, METRICS, arm_inputs
from tools.owod.diagnostics.replay_m_task1_shortlist_pair import STRICT_GATE, pre_shortlist_suppression
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import select_native_representative_refill
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
from util.misc import collate_fn


ARMS = ('control', 'pre_shortlist_nms')


def archived_matches(archive, data, visible, specification, baseline):
    metrics = evaluate_author_benchmark(archive['candidate'], data.coco, visible, [], visible, specification,
                                        include_matched_ids=True)
    if any(metrics[key] != baseline[key] for key in METRICS):
        raise ValueError('Archived locked-refill metrics failed exact parity')
    return {ann for label in visible for ann in metrics['matched_annotation_ids'][label]}


def target_path(ann, model_geometry, matched):
    truth = np.asarray(ann['voc_bbox'])
    selected, selected_queries, layers, emitted, leading = model_geometry
    start = selected_queries[overlaps(truth, selected) > .50]
    hits = [overlaps(truth, boxes) > .50 for boxes in layers]
    final = hits[-1]
    typed = emitted[ann['category_id']]
    if matched:
        if not final[typed].any():
            raise ValueError(f'Archived matched target {ann["id"]} has no qualifying known prediction')
        outcome = 'matched'
    elif not final.any():
        outcome = 'no_final_geometry'
    elif final[typed].any():
        outcome = 'voc_assignment'
    elif (leading[final] == ann['category_id']).any():
        outcome = 'top50_cutoff'
    else:
        outcome = 'wrong_leading_class'
    paths = []
    for slot in start:
        trajectory = [bool(layer[slot]) for layer in hits]
        paths.append(dict(query=int(slot), qualifying_layers=trajectory,
                          first_loss_layer=next((i for i, hit in enumerate(trajectory, 1) if not hit), None)))
    size = 'small' if ann['area'] < 32**2 else 'medium' if ann['area'] < 96**2 else 'large'
    return dict(image_id=ann['image_id'], category=ann['category_id'], size=size, seed_paths=paths,
                final_geometry=bool(final.any()), same_seed_final_geometry=bool(final[start].any()), outcome=outcome)


@torch.inference_mode()
def trace_arm(model, post, data, visible, archive, matches, fold, arm):
    rows, active_counts = {}, {}
    for count, (samples, targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target = targets[0]
        image_id = int(target['image_id'])
        size = target['orig_size'].cuda()
        out = model(samples.to('cuda:0'))
        canonical = post(out, size[None], include_top_indices=True)[0]
        native, refill, _ = select_native_representative_refill(post, out, size, visible, canonical)
        for name, preds in (('native', native), ('candidate', refill)):
            if any(not torch.equal(preds[key], archive[name][image_id][key]) for key in ('boxes', 'scores', 'labels')):
                raise ValueError(f'Archived prediction parity failed on {fold}/{arm} image {image_id}')
        geo = out['geometry']
        active = geo['active'][0]
        active_counts[image_id] = int(active.sum())
        selected = geo['boxes'][0, geo['chosen'][0, active]]
        stages = [layer['pred_boxes'][0] for layer in out['aux_outputs']] + [out['pred_boxes'][0]]
        if len(stages) != 6 or any(not boxes.isfinite().all() for boxes in [selected, *stages]):
            raise ValueError(f'Invalid six-layer query coordinates for image {image_id}')
        probabilities, categories, _ = post.candidate_scores(out)
        top_queries = canonical['top_indices'] // categories.numel()
        emitted = {label: top_queries[canonical['labels'] == label].cpu().numpy() for label in visible}
        leading = categories[probabilities[0].argmax(dim=-1)].cpu().numpy()
        geometry = (author_boxes(selected, size), active.nonzero(as_tuple=True)[0].cpu().numpy(),
                    [author_boxes(boxes, size) for boxes in stages], emitted, leading)
        for ann in data.coco.imgToAnns[image_id]:
            if ann['category_id'] in emitted and ordinary(ann):
                rows[ann['id']] = target_path(ann, geometry, ann['id'] in matches)
        if count == 1 or count % 64 == 0:
            print(f'Evaluating {fold}-{arm} {count}/{len(data)} images', flush=True)
    if set(active_counts) != set(data.ids):
        raise ValueError(f'Incomplete image replay on {fold}/{arm}')
    return rows, active_counts


def summarize(control, candidate):
    if control.keys() != candidate.keys():
        raise ValueError('Training-source target identities changed between arms')
    gained = {key: {'control': control[key], 'candidate': row} for key, row in candidate.items()
              if row['seed_paths'] and not control[key]['seed_paths']}
    counts, first_losses = Counter(), Counter()
    by_size, by_category = defaultdict(Counter), defaultdict(Counter)
    for pair in gained.values():
        row = pair['candidate']
        outcome = row['outcome']
        counts[outcome] += 1
        by_size[row['size']][outcome] += 1
        by_category[row['category']][outcome] += 1
        first_losses.update(str(path['first_loss_layer'] or 'no_loss') for path in row['seed_paths'])
    return dict(targets=len(candidate), newly_covered_selected=len(gained), outcomes=counts,
                by_size=dict(by_size), by_category=dict(by_category),
                same_seed_final_geometry=sum(pair['candidate']['same_seed_final_geometry'] for pair in gained.values()),
                other_query_final_geometry=sum(pair['candidate']['final_geometry']
                                               and not pair['candidate']['same_seed_final_geometry']
                                               for pair in gained.values()),
                novel_final_geometry=sum(pair['candidate']['final_geometry'] and not pair['control']['final_geometry']
                                         for pair in gained.values()),
                first_seed_loss_layers=dict(first_losses),
                selected_coverage_lost=sum(bool(row['seed_paths']) and not candidate[key]['seed_paths']
                                           for key, row in control.items()), gained_targets=gained)


def run(plan, digest, commit, *, preflight):
    score_plan = read_json(verified(plan['score_plan']))
    score = read_json(verified(plan['archived_comparison']))
    inputs = read_json(verified(score_plan['capacity_plan']))
    seal = read_json(verified(score_plan['capacity_preflight']))
    manifest_path = verified(inputs['manifest']).resolve()
    manifest, _ = stage_files(manifest_path, 0)
    extension = Path(MSDA.__file__).resolve()
    if (commit != plan['source_commit'] or score['plan_sha256'] != plan['score_plan']['sha256']
            or score['gate'] != STRICT_GATE or score['passed'] or not score['proxy_only']
            or score['model_forwards'] != plan['model_forwards'] or score['optimizer_updates'] != 0
            or manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or extension.parent != Path.cwd() or file_sha256(extension) != inputs['extension_sha256']):
        raise ValueError('Changed original pair, protocol or pinned runtime')
    root = resolve_image_root(manifest_path, manifest)
    report = dict(state='complete', scope='consumed_training_source_query_attribution', protocol='m-owodb', task=1,
                  formal=False, commit=commit, plan_sha256=digest, model_forwards=0, optimizer_updates=0, folds={})
    for fold in FOLDS:
        panel = seal['panels'][fold]
        annotation = verified(panel['annotation'])
        images = read_json(annotation)['images']
        if {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images} != panel['source_bytes']:
            raise ValueError(f'Changed archived training-source image bytes on {fold}')
        visible = inputs['masks'][fold]
        model, post, args = arm_inputs(inputs, fold, 'control', root)
        data = build_calibration_dataset(root, annotation, lightweight=args.lightweight)
        specification = dict(manifest['evaluation'], test_split='sealed_m_task1_shortlist_pair_training_source',
                             duplicate_test_entries=0, image_source_ids=[row['owod_source_id'] for row in images])
        rows, active_counts = {}, {}
        if not preflight:
            model.to('cuda:0')
        for arm in ARMS:
            archive = torch.load(verified(plan['archived_predictions'][fold][arm]), map_location='cpu', weights_only=True)
            if any(set(archive[key]) != set(data.ids) for key in ('native', 'candidate')):
                raise ValueError(f'Changed image identities on {fold}/{arm}')
            matches = archived_matches(archive, data, visible, specification, score['folds'][fold]['metrics'][arm])
            if not preflight:
                policy = pre_shortlist_suppression() if arm == 'pre_shortlist_nms' else nullcontext()
                with policy:
                    rows[arm], active_counts[arm] = trace_arm(model, post, data, visible, archive, matches, fold, arm)
                report['model_forwards'] += len(data)
        if preflight:
            report['folds'][fold] = dict(images=len(data), exact_archived_metrics=True)
        else:
            if active_counts['control'] != active_counts['pre_shortlist_nms']:
                raise ValueError(f'Active query counts no longer match on {fold}')
            report['folds'][fold] = dict(images=len(data), **summarize(rows['control'], rows['pre_shortlist_nms']))
        print(f'Finished {fold} decoder survival', flush=True)
        del model
    if not preflight and report['model_forwards'] != plan['model_forwards']:
        raise ValueError('Changed decoder trace forward budget')
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--preflight-record', type=Path)
    parser.add_argument('--preflight-sha256')
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not args.preflight:
        record = read_json(verified(dict(path=args.preflight_record, sha256=args.preflight_sha256)))
        if (record['state'], record['plan_sha256'], record['model_forwards']) != ('complete', args.plan_sha256, 0):
            raise ValueError('Trace requires the paired zero-forward preflight')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one admitted RTX 3090 by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('preflight.json' if args.preflight else 'comparison.json')
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        result = run(plan, args.plan_sha256, os.environ['TREE_DETR_DIAGNOSTIC_SHA'], preflight=args.preflight)
        result['gpu_uuid'] = uuid or None
        write_json(path, result)


if __name__ == '__main__':
    main()
