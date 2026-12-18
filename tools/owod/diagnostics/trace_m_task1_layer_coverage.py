"""Replay the sealed G1-6-1 unknown targets through proposal selection and all decoder layers."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, stage_files
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_m_task1_unknown_misses import load_frozen_detector, sealed_panels
from util.misc import collate_fn


EARLY = tuple(f'decoder{i}' for i in range(1, 6))
STAGES = ('dense', 'shortlist', 'selected', *EARLY, 'final')
PRIMARY = 'g1_5_m_round50'
CONTROL = 'g1_6_2_control_round10'


def size_bucket(area):
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def last_coverage(best):
    """A learned query can cover a GT even if no proposal did. Prioritize observed decoder hits."""
    if best['final'] >= .5:
        return 'final'
    if any(best[key] >= .5 for key in EARLY):
        return 'intermediate_decoder'
    for key in ('selected', 'shortlist', 'dense'):
        if best[key] >= .5:
            return key
    return 'never'


def summarize(rows):
    result = {}
    for size in ('all', 'small', 'medium', 'large'):
        group = [row for row in rows if size == 'all' or row['size'] == size]
        result[size] = {
            'count': len(group),
            'covered': {key: sum(row['best_iou'][key] >= .5 for row in group) for key in STAGES},
            'last_coverage': dict(Counter(row['last_coverage'] for row in group)),
        }
    return result


def verify_trace(rows, misses, hits):
    missed_ids = {int(key) for key in misses}
    if set(rows) - hits != missed_ids or not hits <= set(rows):
        raise ValueError('Batch-one matched IDs differ from the archived attribution')
    for key, miss in misses.items():
        row = rows[int(key)]
        if (row['image_id'] != miss['image_id']
                or (row['last_coverage'] != 'final') != (miss['cause'] == 'no_candidate')):
            raise ValueError(f'Changed image or no-candidate membership for annotation {key}')
    return {label: summarize(subset) for label, subset in (
        ('all_unknown', rows.values()),
        ('misses', [rows[index] for index in missed_ids]),
        ('no_candidate', [rows[index] for index in missed_ids if rows[index]['last_coverage'] != 'final']),
    )}


def trace_image(values, size, image_id, annotations, known, rows, *, batch_index=0):
    from tools.owod.diagnostics.run_s_task1_proposal_stages import stage_boxes
    from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes

    targets = [ann for ann in annotations if ann['category_id'] not in known and not ann.get('difficult', 0)]
    if not targets:
        return
    stages = stage_boxes(values, batch_index)
    boxes = {key: author_boxes(stages[key], size) for key in STAGES}
    for ann in targets:
        truth = np.asarray(ann['voc_bbox'])
        best = {key: float(overlaps(truth, candidates).max(initial=0.)) for key, candidates in boxes.items()}
        if not best['selected'] <= best['shortlist'] <= best['dense']:
            raise ValueError('Proposal subsets violate the registered selection order')
        rows[ann['id']] = dict(image_id=image_id, area=ann['area'], size=size_bucket(ann['area']),
                               best_iou=best, last_coverage=last_coverage(best))


@torch.inference_mode()
def replay(model, post, dataset, known, evaluation, batch_size):
    predictions, rows = {}, {}
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    for step, (samples, targets) in enumerate(loader, 1):
        sizes = torch.stack([target['orig_size'] for target in targets]).cuda()
        values = model(samples.to('cuda'))
        for target, result in zip(targets, post(values, sizes), strict=True):
            image_id = int(target['image_id'])
            predictions[image_id] = {key: result[key].cpu() for key in ('scores', 'labels', 'boxes')}
            if batch_size == 1:
                trace_image(values, sizes[0], image_id, dataset.coco.imgToAnns.get(image_id, []), known, rows)
        if step == 1 or step % 128 == 0 or step == len(loader):
            print(f'Batch size {batch_size}: {step}/{len(loader)} batches', flush=True)
    metrics = evaluate_author_benchmark(predictions, dataset.coco, known, [], known, evaluation,
                                        include_matched_ids=True)
    hits = set(metrics['matched_annotation_ids'][-1])
    if batch_size == 1 and len(rows) != metrics['unknown_gt']:
        raise ValueError('Unknown GT count differs from VOC evaluation')
    return rows, hits


def run(plan, panels, root, manifest, output):
    from models.graph_local.discovery import DiscoveryPostProcess
    from tools.owod.gnn_calibration import build_calibration_dataset

    known = manifest['stages'][0]['classes']
    post = DiscoveryPostProcess(known_ids=known, scoring='focal', max_detections=50, representative_refill=True)
    screen = read_json(verified(plan['control_endpoint']))
    if screen['identity']['checkpoint_sha256'] != plan['checkpoints'][CONTROL]['sha256']:
        raise ValueError('Control screening checkpoint mismatch')
    results = {}
    for name, epoch in ((PRIMARY, 49), (CONTROL, 9)):
        model, lightweight = load_frozen_detector(plan, name, epoch, known, 'cuda')
        proposal = model.detr.transformer.instance_proposals
        if proposal.rank_within_level or proposal.match_encoder_counts or proposal.shortlist_multiplier != 12:
            raise ValueError('Unexpected proposal selection policy')
        results[name] = {}
        for label, panel in panels.items():
            print(f'Tracing {name} on {label}', flush=True)
            misses = read_json(verified(plan['prior_misses'][name][label]))
            dataset = build_calibration_dataset(root, verified(panel), lightweight)
            sources = [dataset.coco.imgs[i]['owod_source_id'] for i in dataset.ids]
            evaluation = dict(manifest['evaluation'], image_source_ids=sources, test_split=label,
                              duplicate_test_entries=0, known_only_screening=False)
            rows, hits = replay(model, post, dataset, known, evaluation, batch_size=1)
            summary = verify_trace(rows, misses, hits)
            summary['matched'] = len(hits)
            if name == CONTROL and label == 'holdout1024':
                _, paired_hits = replay(model, post, dataset, known, evaluation, batch_size=2)
                reference = screen['panels'][label]
                expected_hits = round(reference['u_recall'] * reference['unknown_gt'])
                summary['batch_comparison'] = dict(
                    batch1=len(hits), batch2=len(paired_hits), archived_batch2=expected_hits,
                    only_batch1=sorted(hits - paired_hits), only_batch2=sorted(paired_hits - hits),
                    shared=len(hits & paired_hits), reproduced=len(paired_hits) == expected_hits)
            results[name][label] = summary
            write_json(output / f'{name}-{label}-coverage.json', rows)
            print(f'Verified {len(rows)} targets, {len(hits)} hits, '
                  f'{summary["no_candidate"]["all"]["count"]} no-candidate misses', flush=True)
        del model
    return results


def main():
    from models.ops.functions.ms_deform_attn_func import MSDA
    from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (plan['commit'] != commit or plan['gpu_uuid'] != gpu or plan['author_test_evaluations'] != 0
            or plan['optimizer_updates'] != 0 or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']):
        raise ValueError('Changed source, device, or frozen inference contract')
    manifest, files = stage_files(verified(plan['manifest']), 0)
    if manifest['protocol'] != 'm-owodb' or manifest['evaluation']['iou_threshold'] != .5:
        raise ValueError('Expected M-OWODB Task 1 IoU 0.5')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'comparison.json'
    with FileLock(str(args.output / 'probe.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        panels, root = sealed_panels(plan, manifest)
        trained = {alias(im['owod_source_id']) for im in read_json(files['increment_train'])['images']}
        for panel in panels.values():
            if any(alias(im['owod_source_id']) in trained for im in read_json(verified(panel))['images']):
                raise ValueError('Panel overlaps Task 1 training')
        print('Sealed panels verified, no Task 1 training overlap', flush=True)
        smoke()
        results = run(plan, panels, root, manifest, args.output)
        write_json(path, dict(state='complete', run_id=plan['run_id'], task=1, protocol='m-owodb',
                              formal=False, author_test_evaluations=0, optimizer_updates=0, commit=commit,
                              gpu_uuid=gpu, torch_version=str(torch.__version__), plan_sha256=args.plan_sha256,
                              results=results))


if __name__ == '__main__':
    main()
