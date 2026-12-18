"""Attribute known misses on two sealed M Task 1 training-source panels."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, arm_inputs
from tools.owod.diagnostics.replay_m_task1_shortlist_pair import STRICT_GATE
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import compare, select_native_representative_refill
from tools.owod.diagnostics.run_s_task1_fresh_reference import atomic_torch_save
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
from util.misc import collate_fn


CAUSES = ('matched', 'no_final_geometry', 'voc_assignment', 'top50_cutoff', 'wrong_leading_class')


@torch.inference_mode()
def trace_fold(model, post, data, visible, evaluation, refill_gate, output, fold):
    predictions = {'native': {}, 'candidate': {}}
    targets, selections = {}, {}
    for step, (samples, batch_targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        target = batch_targets[0]
        image_id = int(target['image_id'])
        size = target['orig_size'].cuda()
        values = model(samples.to('cuda:0'))
        canonical = post(values, size[None], include_top_indices=True)[0]
        native, refill, selection = select_native_representative_refill(post, values, size, visible, canonical)
        known = native['labels'] != 91
        if (not torch.equal(native['labels'], refill['labels'])
                or any(not torch.equal(native[key][known], refill[key][known]) for key in ('boxes', 'scores'))):
            raise ValueError(f'Changed known predictions or per-image unknown quota for {image_id}')
        predictions['native'][image_id], predictions['candidate'][image_id] = native, refill
        selections[image_id] = selection

        probabilities, categories, _ = post.candidate_scores(values)
        scores = probabilities[0].cpu().numpy()
        categories = categories.tolist()
        final = values['pred_boxes'][0]
        if not final.isfinite().all() or not np.isfinite(scores).all():
            raise ValueError(f'Nonfinite box or score for {image_id}')
        top = canonical['top_indices'].cpu().tolist()
        emitted = {}
        for position in top:
            query, column = divmod(position, len(categories))
            emitted.setdefault(query, []).append(categories[column])
        cutoff = float(canonical['scores'][-1])
        boxes = author_boxes(final, size)
        for ann in data.coco.imgToAnns.get(image_id, []):
            label = ann['category_id']
            if label not in visible or not ordinary(ann):
                continue
            ious = overlaps(np.asarray(ann['voc_bbox']), boxes)
            target_scores = scores[:, categories.index(label)]
            hits = []
            for query in np.flatnonzero(ious > evaluation['iou_threshold']).tolist():
                row = scores[query]
                score = target_scores[query]
                order = np.count_nonzero(row > score) + 1
                hits.append(dict(query=query, iou=float(ious[query]), voc_box=boxes[query].tolist(),
                                 leading_label=categories[int(row.argmax())],
                                 leading_score=float(row.max()), true_score=float(score),
                                 true_rank=int(order), true_rank_last_tied=int(order + (row == score).sum() - 1),
                                 top50_labels=emitted.get(query, []), at_top50_cutoff=bool(score == cutoff)))
            targets[ann['id']] = dict(image_id=image_id, label=label, top50_cutoff=cutoff, queries=hits)
        if step == 1 or step % 64 == 0:
            print(f'Evaluating {fold} {step}/{len(data)} images', flush=True)
    if set(selections) != set(data.ids):
        raise ValueError(f'Incomplete fold {fold}')
    result = compare(predictions, data, visible, evaluation, selections, refill_gate)
    matched_ids = result['metrics']['native']['matched_annotation_ids']
    matched = {ann for label in visible for ann in matched_ids[label]}
    counts = Counter({cause: 0 for cause in CAUSES})
    signals = Counter(other_class_emitted=0, query_absent_from_top50=0, true_score_cutoff_tie=0)
    for ann_id, row in targets.items():
        queries, label = row['queries'], row['label']
        correct_emission = any(label in query['top50_labels'] for query in queries)
        if ann_id in matched:
            if not correct_emission:
                raise ValueError(f'VOC matched target {ann_id} without a qualifying known prediction')
            cause = 'matched'
        elif not queries:
            cause = 'no_final_geometry'
        elif correct_emission:
            cause = 'voc_assignment'
        elif any(query['leading_label'] == label for query in queries):
            cause = 'top50_cutoff'
        else:
            cause = 'wrong_leading_class'
        row['cause'] = cause
        counts[cause] += 1
        if cause in CAUSES[2:]:
            signals['other_class_emitted'] += any(
                any(emitted_label != label for emitted_label in query['top50_labels']) for query in queries)
            signals['query_absent_from_top50'] += any(not query['top50_labels'] for query in queries)
            signals['true_score_cutoff_tie'] += any(query['at_top50_cutoff'] for query in queries)

    atomic_torch_save(predictions, output / f'{fold}-predictions.pt')
    write_json(output / f'{fold}-targets.json', dict(outcomes=counts, targets=targets))
    metrics = {arm: {key: value for key, value in row.items() if key != 'matched_annotation_ids'}
               for arm, row in result['metrics'].items()}
    return dict(images=len(data), ordinary_known_targets=len(targets), outcomes=counts, overlapping_signals=signals,
                metrics=metrics, proxy_matches=result['proxy_matches'], known_emissions_and_matches_identical=True)


def run(args, commit, uuid):
    inputs = read_json(verified(dict(path=args.capacity_plan, sha256=args.capacity_plan_sha256)))
    seal = read_json(verified(dict(path=args.seal, sha256=args.seal_sha256)))
    registered = read_json(verified(inputs['registered_candidate']))
    if (registered['candidate_gate'] != STRICT_GATE or inputs['independent_pair_gate'] != STRICT_GATE
            or (seal['state'], seal['commit'], seal['plan_sha256'], seal['model_forwards'], seal['optimizer_updates'])
            != ('complete', inputs['source_commit'], args.capacity_plan_sha256, 0, 0)):
        raise ValueError('Changed preregistration or zero-forward capacity seal')
    manifest_path = verified(inputs['manifest']).resolve()
    manifest, _ = stage_files(manifest_path, 0)
    evaluation = manifest['evaluation']
    extension = Path(MSDA.__file__).resolve()
    locked = read_json(verified(inputs['locked_parent']))
    if (manifest['protocol'] != 'm-owodb' or evaluation['ap_mode'] != 'integral'
            or evaluation['iou_threshold'] != .50 or locked['locked_inference_rule'] != STRICT_GATE['selector']
            or extension.parent != Path.cwd() or file_sha256(extension) != inputs['extension_sha256']):
        raise ValueError('Changed M protocol, locked refill or the pinned sm_86 extension')
    root = resolve_image_root(manifest_path, manifest)
    folds = {}
    source_aliases, source_bytes = set(), set()
    for fold in FOLDS:
        panel = seal['panels'][fold]
        annotation = verified(panel['annotation'])
        images = read_json(annotation)['images']
        sources = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images}
        aliases, hashes = set(map(alias, sources)), set(sources.values())
        if (sources != panel['source_bytes'] or len(images) != inputs['images_per_fold']
                or len(aliases) != len(images) or len(hashes) != len(images)
                or aliases & source_aliases or hashes & source_bytes):
            raise ValueError(f'Changed or overlapping sealed panel on {fold}')
        source_aliases.update(aliases)
        source_bytes.update(hashes)
        specification = dict(evaluation, test_split='sealed_m_task1_final_box_typing_training_source',
                             duplicate_test_entries=0, image_source_ids=[row['owod_source_id'] for row in images])
        model, post, cfg = arm_inputs(inputs, fold, 'control', root)
        data = build_calibration_dataset(root, annotation, lightweight=cfg.lightweight)
        folds[fold] = trace_fold(model.to('cuda:0'), post, data, inputs['masks'][fold], specification,
                                 inputs['refill_gate'], args.output, fold)
        folds[fold]['mixed_images'] = panel['mixed_images']
        folds[fold]['unrelated_fit_exposed_images'] = panel['unrelated_fit_exposed_images']
        del model
    model_forwards = sum(row['images'] for row in folds.values())
    if model_forwards != registered['budget']['attribution_model_forwards']:
        raise ValueError('Changed preregistered forward budget')
    differences = {fold: row['outcomes']['wrong_leading_class'] - row['outcomes']['top50_cutoff']
                   for fold, row in folds.items()}
    replicated = {'wrong_leading_class': all(x > 0 for x in differences.values()),
                  'top50_cutoff': all(x < 0 for x in differences.values())}
    return dict(state='complete', protocol='m-owodb', task=1, formal=False, proxy_only=True, commit=commit,
                gpu_uuid=uuid, capacity_plan_sha256=args.capacity_plan_sha256, seal_sha256=args.seal_sha256,
                selector=STRICT_GATE['selector'], model_forwards=model_forwards, optimizer_updates=0,
                folds=folds, wrong_class_minus_cutoff=differences, replicated=replicated)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--capacity-plan', type=Path, required=True)
    parser.add_argument('--capacity-plan-sha256', required=True)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified RTX 3090 by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'comparison.json'
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        write_json(path, run(args, os.environ['TREE_DETR_DIAGNOSTIC_SHA'], uuid))


if __name__ == '__main__':
    main()
