"""Trace the fixed G1-4c Current predictions on the sealed Task 2 cohort."""

from argparse import ArgumentParser
from collections import Counter
import math
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch

from models.graph_local.discovery import DiscoveryPostProcess
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import select_native_representative_refill
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.diagnostics.run_task2_masked_pair import CANDIDATE, FROZEN, registered_cohort
from tools.owod.screening_data import verified_fit_path
from util.box_ops import box_cxcywh_to_xyxy


@torch.inference_mode()
def trace(checkpoint, dataset, loader, spec, previous, current, reference=None, localized_targets=None):
    device = torch.device('cuda:0')
    known = previous + current
    model, _ = load_detector(None, checkpoint, device)
    model.eval()
    if model.known_ids != known:
        raise ValueError('The archived detector class scope differs from the sealed plan')
    post = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal')
    predictions = {'native': {}, 'native_representative_refill': {}}
    coverage = {label: Counter(ground_truth=0, localized=0, true_class_first=0, top50=0,
                               first_and_top50=0) for label in current}
    threshold = spec['iou_threshold']
    for step, (samples, (target,)) in enumerate(loader, 1):
        image = int(target['image_id'])
        size = target['orig_size'].to(device)
        values = model(samples.to(device))
        canonical = post(values, size[None], include_top_indices=True)[0]
        native, refill, _ = select_native_representative_refill(post, values, size, known, canonical)
        is_known = native['labels'] != 91
        if (not torch.equal(native['labels'], refill['labels'])
                or any(not torch.equal(native[key][is_known], refill[key][is_known]) for key in ('boxes', 'scores'))):
            raise ValueError('Refill changed the sealed Current readout')
        predictions['native'][image], predictions['native_representative_refill'][image] = native, refill
        height, width = size.tolist()
        boxes = box_cxcywh_to_xyxy(values['pred_boxes'][0]).cpu() * torch.tensor([width, height, width, height])
        voc_boxes = [voc_prediction_box(box) for box in boxes.tolist()]
        probabilities, categories, _ = post.candidate_scores(values)
        if categories.tolist() != known + [91]:
            raise ValueError('Unexpected scoring columns')
        first = categories[probabilities[0, :, :-1].argmax(dim=-1)].cpu().numpy()
        selected = [(int(i) // len(categories), int(label))
                    for i, label in zip(canonical['top_indices'].tolist(), native['labels'].tolist())]
        for ann in dataset.coco.imgToAnns[image]:
            label = ann['category_id']
            if label not in coverage or ann.get('difficult', 0):
                continue
            valid = overlaps(np.asarray(ann['voc_bbox']), voc_boxes) > threshold
            localized = bool(valid.any())
            if localized_targets is not None:
                localized_targets[ann['id']] = localized
            hit = any(valid[i] and label == target_label for i, target_label in selected)
            typed = any(valid[i] and label == target_label and first[i] == label for i, target_label in selected)
            coverage[label].update(ground_truth=1, localized=int(localized),
                                   true_class_first=int((valid & (first == label)).any()),
                                   top50=int(hit), first_and_top50=int(typed))
        if step == 1 or step % 64 == 0:
            print(f'Evaluating sealed panel {step}/{len(dataset)}', flush=True)

    views = {}
    for name, rows in predictions.items():
        metrics = evaluate_author_benchmark(rows, dataset.coco, known, previous, current, spec,
                                            include_current_stats=True)
        current_stats = metrics.pop('current_class_stats')
        slots = Counter(label for row in rows.values() for label in row['labels'].tolist())
        slot_counts = dict(current_slots=sum(slots[label] for label in current),
                           previous_slots=sum(slots[label] for label in previous), unknown_slots=slots[91])
        if reference is not None:
            baseline = reference['views'][name]
            if (metrics.keys() != baseline['metrics'].keys()
                    or any(not math.isclose(value, baseline['metrics'][key], rel_tol=1e-12, abs_tol=1e-12)
                           for key, value in metrics.items())):
                raise ValueError(f'{name} metrics differ from the archived reference')
            if any(count != baseline[key] for key, count in slot_counts.items()):
                raise ValueError(f'{name} slot counts differ from the archived reference')
        if sum(row['gt'] for row in current_stats.values()) != sum(v['ground_truth'] for v in coverage.values()):
            raise ValueError(f'{name} Current counts differ from the annotations')
        counts = Counter(tp=0, duplicate=0, other_released_class=0, partial_same_class=0,
                         unresolved_unknown_overlap=0, unresolved_low_or_no_overlap=0, ignored=0)
        for row in current_stats.values():
            fp = row['fp_sources']
            counts['tp'] += row['tp']
            for label in ('duplicate', 'other_released_class', 'partial_same_class'):
                counts[label] += fp['families'][label]['fp']
            unknown = fp['unresolved_unknown_overlap']
            counts['unresolved_unknown_overlap'] += unknown
            counts['unresolved_low_or_no_overlap'] += fp['families']['unresolved']['fp'] - unknown
        counts['ignored'] = slot_counts['current_slots'] - sum(counts.values())
        if counts['ignored'] < 0:
            raise ValueError('Current predictions were counted more than once')
        views[name] = dict(metrics=metrics, outcomes=counts, classes=current_stats, **slot_counts)
    return dict(views=views, coverage=coverage, total_coverage=sum(coverage.values(), Counter()))


def stage_references(plan, holdout):
    increment = read_json(verified_fit_path(plan['increment_replay']))
    finetune = read_json(verified_fit_path(plan['same_parent_comparison']))
    if (increment['status'], increment['holdout'], increment['optimizer_updates'],
            increment['author_test_evaluations'], increment['forwards']) != ('complete', holdout, 0, 0, 768):
        raise ValueError('Expected the completed sealed same-parent increment replay')
    if (finetune['status'], finetune['comparison_design'], finetune['author_test_evaluations'],
            finetune['plan_sha256']) != ('complete', 'same_parent', 0, plan['same_parent_plan']['sha256']):
        raise ValueError('Expected the completed same-parent comparison')

    refs, checkpoints = {}, {}
    for arm, phase, report, epoch in ((FROZEN, 'increment', increment, 9),
                                      (CANDIDATE, 'increment', increment, 9),
                                      (FROZEN, 'finetune', finetune, 3)):
        name = f'{arm}/{phase}'
        receipt = plan['phases'][name]
        checkpoint = verified_fit_path(receipt['checkpoint'])
        completion = verified_fit_path(receipt['completion'])
        reference = report['rows'][arm]
        endpoint = reference['endpoint']
        if (checkpoint.parent != completion.parent or read_json(completion)['last_epoch'] != epoch
                or (endpoint['checkpoint'], endpoint['sha256'], endpoint['epoch'])
                != (str(checkpoint), receipt['checkpoint']['sha256'], epoch)):
            raise ValueError(f'Unexpected archived stage endpoint {name}')
        refs[name], checkpoints[name] = reference, checkpoint
    return refs, checkpoints


def paired_localization(before, after):
    if before.keys() != after.keys():
        raise ValueError('The stage replays used different Current annotations')
    return dict(persisted=sum(hit and after[ann] for ann, hit in before.items()),
                gained=sum(not hit and after[ann] for ann, hit in before.items()),
                lost=sum(hit and not after[ann] for ann, hit in before.items()),
                missed=sum(not hit and not after[ann] for ann, hit in before.items()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    p = read_json(verified_fit_path(dict(path=args.plan, sha256=args.plan_sha256)))
    mode = p.get('replay_mode', 'current_errors')
    passes = {'current_errors': 2, 'stage_localization': 3}.get(mode)
    if passes is None or (p['optimizer_updates'], p['author_test_evaluations'],
                          p['expected_forwards']) != (0, 0, passes * 384):
        raise ValueError('Expected one read-only pass per archived arm')
    original = read_json(verified_fit_path(p['same_parent_plan']))
    if (original['roadmap_id'], original['protocol'], original['comparison_design'],
            original['formal'], original['author_test_evaluations']) != ('G1-4c', 'm-owodb', 'same_parent', False, 0):
        raise ValueError('Expected the archived same-parent G1-4c plan')
    cohort, holdout, _ = registered_cohort(original)
    if holdout != p['holdout'] or holdout['images'] != 384:
        raise ValueError('Unexpected Task 2 heldout cohort')
    panel = verified_fit_path(holdout)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Expected the verified shared CUDA extension')
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, formal=False,
                    holdout=holdout, optimizer_updates=0, author_test_evaluations=0)
    if mode == 'stage_localization':
        refs, checkpoints = stage_references(p, holdout)
        identity.update(replay_mode=mode, phases=p['phases'])
    else:
        refs, checkpoints = {}, {}
        for arm, weight in (('rank_zero', 1.), ('current_pos2', 2.)):
            comparison = read_json(verified_fit_path(p['comparisons'][arm]))
            checkpoints[arm] = verified_fit_path(p['checkpoints'][arm])
            refs[arm] = comparison['rows'][CANDIDATE]
            reference = refs[arm]['endpoint']
            if (comparison['status'], comparison['known_rank_coef'], comparison.get('current_positive_weight', 1.),
                    comparison['holdout'], reference['checkpoint'], reference['sha256'], reference['epoch']) != (
                    'complete', 0., weight, holdout, str(checkpoints[arm]), p['checkpoints'][arm]['sha256'], 3):
                raise ValueError(f'Unexpected fixed endpoint {arm}')
        identity['checkpoints'] = p['checkpoints']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        preflight = output / 'preflight.json'
        if args.preflight:
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('Current trace differs from its preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not gpu.startswith('GPU-') or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090':
            raise ValueError('Bind one verified RTX 3090 by UUID')
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images']:
            raise ValueError('The Task 2 holdout loader dropped images')
        spec = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask', duplicate_test_entries=0,
                    image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']],
                    diagnostic_current_fp_sources=True, diagnostic_unresolved_unknown_overlap=True)
        previous, current = manifest['stages'][0]['classes'], cohort['training_class_mask']['visible_current']
        reports, target_maps = {}, {}
        for arm, checkpoint in checkpoints.items():
            print(f'Evaluating archived {arm}', flush=True)
            localizations = {} if mode == 'stage_localization' else None
            reports[arm] = trace(checkpoint, dataset, loader, spec, previous, current, refs[arm], localizations)
            if localizations is not None:
                if len(localizations) != p['current_ground_truth']:
                    raise ValueError('Unexpected Current annotation count')
                target_maps[arm] = localizations
        result = dict(identity, status='complete', forwards=passes * len(dataset), reports=reports)
        if mode == 'stage_localization':
            control_increment = target_maps[f'{FROZEN}/increment']
            result['localization_changes'] = {
                'frozen_increment_to_finetune': paired_localization(control_increment, target_maps[f'{FROZEN}/finetune']),
                'frozen_to_candidate_increment': paired_localization(control_increment, target_maps[f'{CANDIDATE}/increment']),
            }
        pin(output / 'comparison.json', result)


if __name__ == '__main__':
    main()
