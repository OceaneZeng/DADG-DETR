"""Attribute frozen M Task 1 unknown misses on the two sealed G1-6-2 panels."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import write_json


CAUSES = ('no_candidate', 'low_rank', 'duplicate_suppressed', 'wrong_class_first')
NEXT = dict(no_candidate='candidate coverage', low_rank='unknown scoring',
            duplicate_suppressed='suppression/refill', wrong_class_first='known/unknown separation')
UNKNOWN = 91


def attribute_miss(ious, native_query_ids, native_labels, final_unknown, unknown_ranks,
                   native_match, threshold):
    """Attribute a miss in order of geometry, refill, class emission, and rank."""
    best = int(np.argmax(ious))
    geometry = set(np.flatnonzero(ious >= threshold).tolist())
    qualifying = set(np.flatnonzero(ious > threshold).tolist())
    native_unknown = set(native_query_ids[native_labels == UNKNOWN].tolist())
    removed = native_unknown - final_unknown
    final_geometry = bool(qualifying & final_unknown)
    known_locations = np.flatnonzero((native_query_ids == best) & (native_labels != UNKNOWN))
    unknown_locations = np.flatnonzero((native_query_ids == best) & (native_labels == UNKNOWN))
    known_first = bool(len(known_locations) and
                       (not len(unknown_locations) or known_locations[0] < unknown_locations[0]))
    if not geometry:
        cause = 'no_candidate'
    elif native_match or (qualifying & removed and not final_geometry):
        cause = 'duplicate_suppressed'
    elif known_first:
        cause = 'wrong_class_first'
    else:
        cause = 'low_rank'
    rank = int(min(unknown_ranks[index] for index in geometry)) if geometry else None
    return dict(cause=cause, best_query=best, best_iou=float(ious[best]), candidate_queries=len(geometry),
                unknown_quota=len(native_unknown), best_candidate_unknown_rank=rank,
                above_native_quota=rank is not None and rank <= len(native_unknown),
                native_match_lost=native_match, qualifying_unknown_removed=len(qualifying & removed),
                best_emitted_known_first=known_first, voc_assignment_conflict=final_geometry,
                only_threshold_ties=bool(geometry and not qualifying))


def dominant_cause(counts):
    values = sorted(CAUSES, key=counts.get, reverse=True)
    if counts[values[0]] == counts[values[1]]:
        return None
    return values[0]


def decision(panels):
    counts = [panel['miss_counts'] for panel in panels.values()]
    leaders = [dominant_cause(row) for row in counts]
    if not leaders[0] or len(set(leaders)) != 1:
        return dict(cause=None, direction=None, reason='panels_tied_or_disagree')
    cause = leaders[0]
    if cause == 'low_rank':
        # Some VOC misses already have an emitted overlapping Unknown, or only
        # have an IoU exactly at the cutoff. Do not treat these as evidence of a
        # ranking bottleneck when they can change the leading cause.
        for panel, row in zip(panels.values(), counts):
            other = max(row[key] for key in CAUSES if key != cause)
            if row[cause] - panel['low_rank_unresolved'] <= other:
                return dict(cause=None, direction=None, reason='low_rank_lead_depends_on_unresolved_matches')
    return dict(cause=cause, direction=NEXT[cause], reason='largest_miss_count_on_both_panels')


def sealed_panels(plan, manifest):
    preflight = read_json(verified(plan['panel_seal']))
    panels = preflight['panels']
    if set(panels) != {'holdout1024', 'reference128'}:
        raise ValueError('Use both original G1-6-2 sealed training-source panels')
    author = {alias(name) for name in manifest['evaluation']['image_source_ids']}
    used_names, used_bytes = set(), set()
    image_root = resolve_image_root(Path(plan['manifest']['path']), manifest)
    for label, count in (('holdout1024', 1024), ('reference128', 128)):
        record = panels[label]
        items = read_json(verified(record))['images']
        names = {alias(row['owod_source_id']) for row in items}
        fingerprints = {row['owod_source_id']: file_sha256(image_root / row['file_name']) for row in items}
        byte_hashes = set(fingerprints.values())
        if (len(items) != count or len(names) != count or len(byte_hashes) != count
                or author & names or used_names & names or used_bytes & byte_hashes
                or fingerprints != record['image_sha256']):
            raise ValueError(f'Changed or overlapping sealed input: {label}')
        used_names.update(names)
        used_bytes.update(byte_hashes)
    return panels, image_root


def score_panel(model, native_post, refill_post, dataset, known, evaluation, device):
    import torch
    from torch.utils.data import DataLoader
    from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import select_native_representative_refill
    from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
    from util.misc import collate_fn

    native, refill, geometry = {}, {}, {}
    with torch.inference_mode():
        loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
        for step, (samples, targets) in enumerate(loader, 1):
            target = targets[0]
            image = int(target['image_id'])
            size = target['orig_size'].to(device)
            values = model(samples.to(device))
            canonical = native_post(values, size[None], include_top_indices=True)[0]
            final = refill_post(values, size[None], include_top_indices=True)[0]
            native[image], refill[image], _ = select_native_representative_refill(
                native_post, values, size, known, canonical)
            if any(not torch.equal(final[key].cpu(), value) for key, value in refill[image].items()):
                raise ValueError(f'Refill predictions differ from endpoint postprocessing for image {image}')
            _, categories, raw = native_post.candidate_scores(values)
            divisor = len(categories)
            native_queries = (canonical['top_indices'] // divisor).cpu().numpy()
            native_labels = canonical['labels'].cpu().numpy()
            final_unknown = set((final['top_indices'][final['labels'] == UNKNOWN] // divisor).cpu().tolist())
            order = raw[0].argsort(descending=True, stable=True).cpu().numpy()
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            boxes = author_boxes(values['pred_boxes'][0], size)
            for ann in dataset.coco.imgToAnns.get(image, []):
                if ann['category_id'] not in known and not ann.get('difficult', 0):
                    geometry[ann['id']] = (image, overlaps(np.asarray(ann['voc_bbox']), boxes),
                                           native_queries, native_labels, final_unknown, ranks)
            if step == 1 or step % 128 == 0:
                print(f'Inference {step}/{len(loader)} batches', flush=True)

    def evaluate(predictions, rank=False):
        return evaluate_author_benchmark(
            predictions, dataset.coco, known, [], known, evaluation,
            include_matched_ids=True, include_unknown_rank_precision=rank)

    native_hits = set(evaluate(native)['matched_annotation_ids'][-1])
    metrics = evaluate(refill, rank=True)
    hits = set(metrics.pop('matched_annotation_ids')[-1])
    if len(geometry) != metrics['unknown_gt'] or not (native_hits | hits) <= geometry.keys():
        raise ValueError('Trace targets differ from VOC evaluation targets')
    misses = {}
    for ann_id in sorted(geometry.keys() - hits):
        image, *args = geometry[ann_id]
        misses[ann_id] = dict(image_id=image, **attribute_miss(
            *args, ann_id in native_hits, evaluation['iou_threshold']))
    totals = Counter(row['cause'] for row in misses.values())
    report = dict(images=len(dataset), metrics=metrics, matched=len(hits), missed=len(misses),
                  miss_counts={cause: totals[cause] for cause in CAUSES},
                  native_matches=len(native_hits), refill_new_matches=len(hits - native_hits),
                  refill_lost_matches=len(native_hits - hits),
                  low_rank_unresolved=sum(row['cause'] == 'low_rank' and (
                      row['voc_assignment_conflict'] or row['only_threshold_ties'] or row['above_native_quota'])
                                          for row in misses.values()),
                  voc_assignment_conflicts=sum(row['voc_assignment_conflict'] for row in misses.values()))
    return report, misses


def load_frozen_detector(plan, name, expected_epoch, known, device):
    import torch
    from tools.owod.gnn_calibration import load_detector

    record = plan['checkpoints'][name]
    path = verified(record)
    config = read_json(verified(record['config']))
    if ((record['epoch'], config['epochs'], config['owod_stage'], config['discovery_scoring'],
         config['instance_mode'], config['owod_manifest_sha256'], config['owod_known_class_ids'])
            != (expected_epoch, expected_epoch + 1, 0, 'focal', 'matched', plan['manifest']['sha256'], known)):
        raise ValueError(f'Unexpected source model configuration: {name}')
    model, _ = load_detector(Namespace(**config), path, torch.device(device))
    return model.eval(), config['lightweight']


def run(plan, panels, image_root, manifest, output, device):
    from models.graph_local.discovery import DiscoveryPostProcess
    from tools.owod.gnn_calibration import build_calibration_dataset

    known = manifest['stages'][0]['classes']
    opts = dict(known_ids=known, scoring='focal', max_detections=50)
    native_post = DiscoveryPostProcess(**opts)
    refill_post = DiscoveryPostProcess(**opts, representative_refill=True)
    results = {}
    for name, expected_epoch in (('g1_5_m_round50', 49), ('g1_6_2_control_round10', 9)):
        model, lightweight = load_frozen_detector(plan, name, expected_epoch, known, device)
        results[name] = {}
        for label, panel in panels.items():
            dataset = build_calibration_dataset(image_root, verified(panel), lightweight)
            identities = [dataset.coco.imgs[i]['owod_source_id'] for i in dataset.ids]
            evaluation = dict(manifest['evaluation'], image_source_ids=identities, test_split=label,
                              duplicate_test_entries=0)
            print(f'Evaluating {name} on {label}', flush=True)
            result, misses = score_panel(model, native_post, refill_post, dataset, known, evaluation, device)
            write_json(output / f'{name}-{label}-misses.json', misses)
            results[name][label] = result
        del model
    return results


def main():
    import torch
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
    if (commit != plan['commit'] or gpu != plan['gpu_uuid'] or plan['author_test_evaluations'] != 0
            or plan['optimizer_updates'] != 0 or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']):
        raise ValueError('Changed G1-6-1 source, device, or inference-only contract')
    manifest_path = verified(plan['manifest'])
    manifest, files = stage_files(manifest_path, 0)
    if manifest['protocol'] != 'm-owodb' or manifest['evaluation']['iou_threshold'] != .5:
        raise ValueError('Expected the pinned M-OWODB VOC protocol')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'comparison.json'
    with FileLock(str(args.output / 'probe.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        panels, root = sealed_panels(plan, manifest)
        trained = {alias(im['owod_source_id']) for im in read_json(files['increment_train'])['images']}
        overlap = {label: sum(alias(im['owod_source_id']) in trained
                             for im in read_json(verified(panel))['images'])
                   for label, panel in panels.items()}
        print(f'Sealed data verified; formal Task 1 training overlap: {overlap}', flush=True)
        smoke()
        results = run(plan, panels, root, manifest, args.output, 'cuda')
        verdicts = {name: decision(rows) for name, rows in results.items()}
        primary, control = (verdicts[key] for key in ('g1_5_m_round50', 'g1_6_2_control_round10'))
        write_json(path, dict(state='complete', task=1, protocol='m-owodb', formal=False,
                             author_test_evaluations=0, optimizer_updates=0, commit=commit, gpu_uuid=gpu,
                             torch_version=str(torch.__version__), plan_sha256=args.plan_sha256,
                             formal_training_image_overlap=overlap, results=results, verdicts=verdicts,
                             control_agrees=primary['cause'] is not None and primary['cause'] == control['cause']))


if __name__ == '__main__':
    main()
