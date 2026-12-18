"""Reconcile G1-6-4 batch-two coverage, emission, VOC matching and known-class changes."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.graph_local.discovery import DiscoveryPostProcess, build_discovery_postprocessor
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.run_m_task1_clean_parent import training_args
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run
from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
from tools.owod.diagnostics.trace_m_task1_unknown_misses import UNKNOWN, sealed_panels
from util.misc import collate_fn


def trace(annotations, image, boxes, scores, native, final, archived, rows):
    # Top-50 is over query/class pairs. A known emission at the same query
    # does not by itself preclude Unknown. Measure slot competition separately.
    width = scores.shape[1]
    indices = native['top_indices'].cpu().numpy()
    known = indices[indices % width != width - 1] // width
    native_u = set((indices[indices % width == width - 1] // width).tolist())
    final_u = set((final['top_indices'][final['labels'] == UNKNOWN] // width).tolist())
    for ann in annotations:
        key = ann['id']
        ref = archived[str(key)]
        ious = overlaps(np.asarray(ann['voc_bbox']), boxes)
        best = float(ious.max())
        if (ref['image_id'] != image or (best >= .5) != (ref['last_coverage'] == 'final')
                or key in rows):
            raise ValueError(f'Changed final coverage for image {image}, annotation {key}')
        qualifying = np.flatnonzero(ious > .5)
        row = dict(image=image, size=ref['size'], best=best, covered=best >= .5,
                   native_overlap=len(native_u.intersection(qualifying)),
                   final_overlap=len(final_u.intersection(qualifying)),
                   known_slots=int(np.isin(known, qualifying).sum()), native_quota=len(native_u))
        if len(qualifying):
            q = int(qualifying[scores[qualifying, -1].argmax()])
            score = scores[q, -1]
            higher = scores > score
            # Strictly inside the cut after removing only known scores on
            # qualifying queries, even under adverse tie breaking.
            remaining = scores >= score
            remaining[qualifying, :-1] = False
            row.update(query=q, unknown_score=float(score), global_rank=1 + int(higher.sum()),
                       unknown_rank=1 + int(higher[:, -1].sum()), known_at_query=bool(q in known),
                       rescued_without_overlapping_known=bool(higher.sum() >= 50 and remaining.sum() <= 50))
        rows[key] = row


def outcome(row):
    if not row['covered']:
        return 'uncovered'
    if row['hit']:
        return 'hit'
    if 'query' not in row:
        return 'iou_tie'
    if row['final_overlap']:
        return 'voc_conflict'
    if row['native_overlap']:
        return 'refill_removed'
    if row['rescued_without_overlapping_known']:
        return 'known_slot_preemption'
    if row['global_rank'] <= 50:
        return 'top50_tie'
    return 'outside_top50'


def cpu_result(result):
    return {key: result[key].cpu() for key in ('scores', 'labels', 'boxes')}


@torch.inference_mode()
def replay(model, args, label, record, arm, expected, archived=None, *, coverage_trace=None,
           observe_batch=None):
    proxy = archived is not None or coverage_trace is not None
    if coverage_trace is not None:
        from tools.owod.diagnostics.trace_m_task1_layer_coverage import summarize, trace_image
        archived = {}
    known = args.owod_known_class_ids
    data = build_calibration_dataset(Path(args.owod_image_root), verified(record), args.lightweight)
    loader = DataLoader(data, batch_size=2, collate_fn=collate_fn)
    spec = dict(args.owod_evaluation)
    if proxy:
        spec.update(known_only_screening=False, test_split=label, duplicate_test_entries=0,
                    image_source_ids=[data.coco.imgs[i]['owod_source_id'] for i in data.ids])
        native = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal')
        post = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal', representative_refill=True)
    else:
        post = build_discovery_postprocessor(args)
        spec.update(diagnostic_current_precision=True)
    predictions, before, rows = {}, {}, {}
    for step, (samples, targets) in enumerate(loader, 1):
        sizes = torch.stack([target['orig_size'] for target in targets]).cuda()
        samples = samples.to('cuda')
        values = model(samples)
        if proxy:
            original = native(values, sizes, include_top_indices=True)
            scores = native.candidate_scores(values)[0].cpu().numpy()
        results = post(values, sizes, include_top_indices=True)
        if proxy and observe_batch is not None:
            observe_batch(samples, targets, values, scores, original)
        for i, (target, result) in enumerate(zip(targets, results, strict=True)):
            image = int(target['image_id'])
            predictions[image] = cpu_result(result)
            if proxy:
                before[image] = cpu_result(original[i])
                anns = [a for a in data.coco.imgToAnns.get(image, [])
                        if a['category_id'] not in known and not a.get('difficult', 0)]
                if coverage_trace is not None:
                    trace_image(values, sizes[i], image, anns, known, coverage_trace, batch_index=i)
                    archived.update({str(a['id']): coverage_trace[a['id']] for a in anns})
                trace(anns, image, author_boxes(values['pred_boxes'][i], sizes[i]), scores[i],
                      original[i], result, archived, rows)
        if step == 1 or step % 128 == 0 or step == len(loader):
            print(f'{arm} {label}: Inference {step}/{len(loader)} batches', flush=True)
    metrics = evaluate_author_benchmark(predictions, data.coco, known, [], known, spec,
                                        include_matched_ids=True, include_wi_sources=proxy,
                                        include_current_stats=not proxy)
    ids = metrics.pop('matched_annotation_ids')
    if not proxy:
        if expected is not None and metrics['known_ap50'] != expected['known_ap50']:
            raise ValueError('Known-only replay differs from the archived endpoint')
        return metrics, {i for k in known for i in ids[k]}
    if coverage_trace is not None:
        metrics['coverage'] = summarize(coverage_trace.values())
    if expected is not None:
        for field, value in expected['panels'][label].items():
            if field != 'coverage' and metrics[field] != value:
                raise ValueError(f'{arm} {label} {field} changed: {metrics[field]} vs {value}')
    native_ids = evaluate_author_benchmark(before, data.coco, known, [], known, spec,
                                           include_matched_ids=True)['matched_annotation_ids']
    native_hits, hits = set(native_ids[-1]), set(ids[-1])
    if set(rows) != set(map(int, archived)) or not (native_hits | hits) <= rows.keys():
        raise ValueError('Different annotation universe')
    for key, row in rows.items():
        row.update(hit=key in hits, native_hit=key in native_hits)
        if (row['hit'] and not row['final_overlap']) or (row['native_hit'] and not row['native_overlap']):
            raise ValueError('VOC match without a qualifying box')
        row['outcome'] = outcome(row)
    sources = metrics['wi_sources']
    for entry in sources.values():
        entry.pop('by_proxy')
    prefix = {k: sum(s[k] for s in sources.values()) for k in ('open', 'total', 'full_open')}
    if (prefix['open'] / max(1, prefix['total']) != metrics['wi']
            or prefix['full_open'] != metrics['a_ose'] or spec['wi_recall'] != .8):
        raise ValueError('WI or A-OSE mismatch')
    metrics.update(wi_prefix=prefix, native_hits=len(native_hits), refill_added=len(hits - native_hits),
                   refill_lost=len(native_hits - hits))
    return metrics, rows


def summarize(pairs):
    groups = {}
    for name, flags in [('gained', (False, True)), ('lost', (True, False)),
                        ('retained', (True, True)), ('neither', (False, False))]:
        group = [(x, y) for x, y in pairs if (x['covered'], y['covered']) == flags]
        groups[name] = dict(
            count=len(group), transitions=dict(Counter(x['outcome'] + '->' + y['outcome'] for x, y in group)),
            hits_gained=sum(y['hit'] and not x['hit'] for x, y in group),
            hits_lost=sum(x['hit'] and not y['hit'] for x, y in group),
            both_hits=sum(x['hit'] and y['hit'] for x, y in group),
            known_emitted_on_misses=[sum(bool(row[i]['known_slots']) and not row[i]['hit'] for row in group)
                                     for i in (0, 1)])
    return groups


def reconcile(control, coverage, required):
    if control.keys() != coverage.keys() or any(control[k]['image'] != coverage[k]['image'] for k in control):
        raise ValueError('Unpaired annotations')
    pairs = [(control[k], coverage[k]) for k in control]
    groups = summarize(pairs)
    counts = dict(gt=len(pairs), final_gained=groups['gained']['count'], final_lost=groups['lost']['count'])
    for name, rows in [('control', control), ('coverage', coverage)]:
        counts[name + '_hits'] = sum(r['hit'] for r in rows.values())
        counts[name + '_final'] = sum(r['covered'] for r in rows.values())
    if (any(counts[k] != v for k, v in required.items())
            or sum(v['hits_gained'] - v['hits_lost'] for v in groups.values())
            != counts['coverage_hits'] - counts['control_hits']):
        raise ValueError(f'Cannot reconcile sealed panel: {counts}')
    return dict(counts=counts, groups=groups, by_size={
        s: summarize([(x, y) for x, y in pairs if x['size'] == s]) for s in ('small', 'medium', 'large')})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    prior = read_json(verified(plan['prior_plan']))
    comparison = read_json(verified(plan['prior_comparison']))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (plan['commit'] != commit or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']
            or any(prior[k] != plan[k] for k in ('manifest', 'known_holdout', 'panel_seal'))
            or comparison['plan_sha256'] != plan['prior_plan']['sha256']
            or comparison['torch_version'] != str(torch.__version__)
            or (plan['roadmap_id'], plan['batch_size'], plan['optimizer_updates'], plan['author_test_evaluations'])
            != ('G1-6-4a', 2, 0, 0)):
        raise ValueError('Changed audit identity')
    output = cli.output.resolve()
    with FileLock(str(output / 'audit.lock'), timeout=0):
        smoke()
        args = training_args(prior, 'control', output, 'cuda')
        configure_run(args)
        panels, _ = sealed_panels(plan, read_json(verified(plan['manifest'])))
        if (args.batch_size, args.num_queries, args.owod_max_detections, args.owod_evaluation['iou_threshold'],
                args.owod_evaluation['ap_mode']) != (2, 100, 50, .5, 'integral'):
            raise ValueError('Different endpoint settings')
        report = dict(run_id=plan['run_id'], commit=commit, plan_sha256=cli.plan_sha256, gpu_uuid=plan['gpu_uuid'],
                      formal=False, optimizer_updates=0, author_test_evaluations=0, batch_size=2)
        write_json(output / 'preflight.json', report)
        paired, known_ids = {}, {}
        for arm in ('control', 'coverage'):
            checkpoint = plan['checkpoints'][arm]
            config = read_json(verified(checkpoint['config']))
            if (checkpoint['sha256'] != comparison[arm]['identity']['checkpoint_sha256']
                    or config['owod_manifest_sha256'] != plan['manifest']['sha256']
                    or config['epochs'] != 10 or config['batch_size'] != 2):
                raise ValueError(f'Checkpoint identity mismatch: {arm}')
            model, _ = load_detector(args, verified(checkpoint), torch.device('cuda'))
            model.eval()
            stats, paired[arm] = {}, {}
            for label, panel in panels.items():
                archived = read_json(verified(plan['prior_traces'][arm][label]))
                stats[label], paired[arm][label] = replay(model, args, label, panel, arm, comparison[arm], archived)
                write_json(output / arm / f'{label}.json', paired[arm][label])
            stats['known'], known_ids[arm] = replay(model, args, 'known_holdout', plan['known_holdout'],
                                                     arm, comparison[arm])
            report[arm] = stats
            write_json(output / arm / 'endpoint.json', stats)
            del model
        report['known_hits'] = dict(gained=len(known_ids['coverage'] - known_ids['control']),
                                    lost=len(known_ids['control'] - known_ids['coverage']))
        report['paired'] = {k: reconcile(paired['control'][k], paired['coverage'][k],
                                         plan['required_reconciliation'][k]) for k in panels}
        write_json(output / 'comparison.json', report)
        print('Reconciled both panels and known-only holdout', flush=True)


if __name__ == '__main__':
    main()
