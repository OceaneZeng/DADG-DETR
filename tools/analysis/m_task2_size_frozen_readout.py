"""Trace size-specific geometry on the sealed M Task 2 Current panels."""

from argparse import ArgumentParser
from collections import Counter
from itertools import accumulate
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from models.graph_local.instance_proposals import nearby_anchor_ids
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.analysis.m_task2_size_capacity import SIZES, box_size
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import ordinary
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import voc_boxes
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_s_task1_proxy_geometry import STAGES, dense_target_trace, layer_boxes
from util.box_ops import box_cxcywh_to_xyxy, box_iou, box_xyxy_to_cxcywh


def normalized_source_boxes(annotations, scale, target):
    source = scale.new_tensor([ann['bbox'] for ann in annotations])
    source[:, 2:] += source[:, :2]
    boxes = box_xyxy_to_cxcywh((source / scale).clamp(0., 1.))
    transformed = target['boxes'].to(boxes)
    if not torch.isclose(boxes[:, None], transformed, atol=3e-7, rtol=0.).all(-1).any(-1).all():
        raise ValueError('Reconstructed normalized boxes do not match the deterministic data loader')
    return boxes


def shortlist_roles(annotations, state, valid, shortlist, dense, scale, target):
    boxes = normalized_source_boxes(annotations, scale, target)
    nearby = nearby_anchor_ids(boxes, state['anchors'][0], valid)
    cells = valid[shortlist]
    boundaries = list(accumulate(mask[0].numel() for mask in state['masks']))[:-1]
    levels = torch.bucketize(cells, cells.new_tensor(boundaries), right=True).cpu().numpy()
    ious = np.stack([overlaps(np.asarray(ann['voc_bbox']), dense) for ann in annotations])
    membership = torch.isin(cells, nearby.flatten()).cpu().numpy()
    by_id = {ann['id']: index for index, ann in enumerate(annotations)}
    return levels, ious, membership, by_id


def read_quality_support(annotations, state, selector, scale, target, *, calibration=False, current_annotations=None):
    valid = torch.where(state['valid'][0])[0]
    priority = state['logits'][0]
    if selector.rank_within_level:
        priority = selector.within_level_scores(priority, state['masks'], 0)
    scores = priority[valid]
    cutoff_rank = min(len(valid), state['chosen'].shape[1] * selector.shortlist_multiplier)
    shortlist = scores.topk(cutoff_rank).indices
    shortlist_index = shortlist.cpu().numpy()
    double = scores.topk(min(len(valid), cutoff_rank * 2)).indices
    coords = box_cxcywh_to_xyxy(state['boxes'][0, valid]) * scale
    dense = voc_boxes(coords)
    boxes = normalized_source_boxes(annotations, scale, target)
    neighbors = nearby_anchor_ids(boxes, state['anchors'][0], valid)
    roles = None
    if current_annotations is not None:
        roles = shortlist_roles(current_annotations, state, valid, shortlist, dense[shortlist_index], scale, target)
    rows = {}
    for ann, nearby, box in zip(annotations, neighbors, boxes, strict=True):
        voc_iou = overlaps(np.asarray(ann['voc_bbox']), dense)
        eligible = voc_iou > .50
        if not eligible.any() or eligible[shortlist_index].any():
            raise ValueError(f'Expected a dense hit outside the native shortlist: {ann["id"]}')
        indices = torch.as_tensor(np.flatnonzero(eligible), device=valid.device)
        best_score = scores[indices].amax()
        best_rank = int((scores > best_score).sum()) + 1
        rows[ann['id']] = dict(
            eligible_cells=len(indices), native_nearby_eligible_cells=int(torch.isin(nearby, valid[indices]).sum()),
            native_cutoff_rank=cutoff_rank, best_rank=best_rank, best_rank_ratio=best_rank / cutoff_rank,
            best_rank_tie_size=int((scores == best_score).sum()), within_double_cutoff=bool(eligible[double.cpu().numpy()].any()),
        )
        if calibration and rows[ann['id']]['native_nearby_eligible_cells']:
            nearby_valid = torch.searchsorted(valid, nearby)
            overlap = torch.as_tensor(voc_iou[nearby_valid.cpu().numpy()], device=nearby.device)
            good = overlap > .50
            low = overlap <= .30
            raw = state['logits'][0, nearby]
            probe = raw[good].amax()
            native_neighborhood_scores = scores[nearby_valid]
            native_probe = native_neighborhood_scores[good].amax()
            native_rank = int((scores > native_probe).sum()) + 1
            neighborhood_rank = int((native_neighborhood_scores > native_probe).sum()) + 1
            continuous = box_iou(box_cxcywh_to_xyxy(box[None]),
                                 box_cxcywh_to_xyxy(state['boxes'][0, nearby]))[0][0]
            rows[ann['id']]['calibration'] = dict(
                inversion=bool((raw[low] > probe).any()), low_iou_neighbors=int(low.sum()),
                ranked_supported_cell=native_rank, rank_among_supervised_neighbors=neighborhood_rank,
                outside_neighbors_ranked_ahead=native_rank - neighborhood_rank,
                cells=[dict(voc_iou=float(voc), continuous_iou=float(iou), quality_probability=float(score))
                       for voc, iou, score in zip(overlap.tolist(), continuous.tolist(), raw.sigmoid().tolist(), strict=True)],
            )
            if roles is not None:
                levels, current_ious, membership, by_id = roles
                index = by_id[ann['id']]
                other_overlap = np.maximum(current_ious[:index].max(axis=0, initial=0.),
                                           current_ious[index + 1:].max(axis=0, initial=0.))
                target_overlap = current_ious[index]
                outranks = (scores[shortlist] > native_probe).cpu().numpy()
                target_neighborhood = torch.isin(valid[shortlist], nearby).cpu().numpy()
                composition = Counter()
                for level, target_iou, other_iou, covered, local in zip(
                        levels[outranks], target_overlap[outranks], other_overlap[outranks],
                        membership[outranks], target_neighborhood[outranks], strict=True):
                    target_band = 'target_iou_le_0_30' if target_iou <= .30 else 'target_iou_0_30_to_0_50'
                    other_band = 'other_current_iou_gt_0_50' if other_iou > .50 else 'other_current_iou_le_0_50'
                    role = ('own_current_neighborhood' if local else
                            'other_current_neighborhood' if covered else 'outside_current_neighborhoods')
                    composition[int(level), target_band, other_band, role] += 1
                ties = int((scores[shortlist] == native_probe).sum())
                if int(outranks.sum()) + ties != cutoff_rank:
                    raise ValueError(f'Changed native cutoff relative to eligible rank: {ann["id"]}')
                rows[ann['id']]['cutoff_composition'] = dict(
                    outranking_cells=int(outranks.sum()), tied_cells=ties,
                    counts=[dict(level=level, target_overlap=tb, other_current_overlap=ob, neighborhood=role, cells=count)
                            for (level, tb, ob, role), count in sorted(composition.items())],
                )
    return rows


@torch.inference_mode()
def trace_panel(model, path, root, current, device, quality_support=None, *, calibration=False, composition=False):
    data, loader = make_loader(root, path, 1, 2)
    transformer = model.detr.transformer
    tracked = {}
    seen = set()
    for index, (samples, targets) in enumerate(loader, 1):
        target, = targets
        image_id = int(target['image_id'])
        if image_id in seen:
            raise ValueError(f'Duplicate panel image: {image_id}')
        seen.add(image_id)
        height, width = target['orig_size'].tolist()
        outputs = model(samples.to(device))
        scale = outputs['pred_boxes'].new_tensor([width, height, width, height])
        _, layers, _ = layer_boxes(outputs, scale, transformer.decoder.num_layers)
        annotations = [ann for ann in data.coco.imgToAnns[image_id]
                       if ann['category_id'] in current and ordinary(ann)]
        hits = {ann['id']: [bool((overlaps(np.asarray(ann['voc_bbox']), layer) > .50).any())
                            for layer in layers] for ann in annotations}
        misses = [ann for ann in annotations if not hits[ann['id']][-1]]
        encoder = dense_target_trace(misses, outputs['geometry'], transformer.instance_proposals, scale) if misses else {}
        if quality_support is not None:
            relevant = [ann for ann in misses if box_size(ann) != 'small'
                        and encoder[ann['id']]['dense'] > .50 >= encoder[ann['id']]['shortlist']]
            if relevant:
                quality_support.update(read_quality_support(relevant, outputs['geometry'],
                                                            transformer.instance_proposals, scale, target,
                                                            calibration=calibration,
                                                            current_annotations=annotations if composition else None))
        for ann in annotations:
            key = ann['id']
            if key in tracked:
                raise ValueError(f'Duplicate panel target: {key}')
            maxima = encoder.get(key)
            if maxima is not None and not 0 <= maxima['active'] <= maxima['shortlist'] <= maxima['dense'] <= 1:
                raise ValueError(f'Invalid nested encoder coverage for target {key}')
            tracked[key] = dict(image_id=image_id, category=ann['category_id'], size=box_size(ann),
                                decoder_hits=hits[key], encoder_max_iou=maxima)
        if index == 1 or index == len(loader) or index % 32 == 0:
            print(f'{Path(path).stem}: traced {index}/{len(loader)} images', flush=True)
    if seen != set(data.ids):
        raise ValueError(f'Incomplete panel image coverage: {path}')
    return tracked, len(seen)


def summarize(rows):
    groups = {key: Counter() for key in (*SIZES, 'medium_or_large')}
    for row in rows.values():
        size = row['size']
        keys = (size,) if size == 'small' else (size, 'medium_or_large')
        for key in keys:
            counts = groups[key]
            counts['targets'] += 1
            if row['decoder_hits'][-1]:
                continue
            counts['misses'] += 1
            counts.update({stage: value > .50 for stage, value in row['encoder_max_iou'].items()})
            counts.update({f'decoder_{index}': hit for index, hit in enumerate(row['decoder_hits'], 1)})
    names = ('targets', 'misses', *STAGES, *(f'decoder_{index}' for index in range(1, 7)))
    return {key: {name: counts[name] for name in names} for key, counts in groups.items()}


def support_report(summary, rows, support, reference):
    archive = checked(reference['path'], reference['sha256'])
    old_rows = archive['targets']
    if summary != reference['sizes'] or old_rows.keys() != {str(key) for key in rows}:
        raise ValueError('Frozen stage totals or target identities changed')
    for key, row in rows.items():
        old = old_rows[str(key)]
        if any(row[k] != old[k] for k in ('image_id', 'size', 'category', 'decoder_hits')):
            raise ValueError(f'Changed archived target or decoder geometry: {key}')
        if not row['decoder_hits'][-1] and any(
                (row['encoder_max_iou'][stage] > .50) != (old['encoder_max_iou'][stage] > .50) for stage in STAGES):
            raise ValueError(f'Changed archived encoder geometry: {key}')
    totals = summary['medium_or_large']
    if len(support) != totals['dense'] - totals['shortlist']:
        raise ValueError('Changed quality-support primary cohort')
    supported = sum(bool(row['native_nearby_eligible_cells']) for row in support.values())
    return dict(primary_targets=len(support), native_quality_supported=supported,
                native_quality_unsupported=len(support) - supported,
                within_double_cutoff=sum(row['within_double_cutoff'] for row in support.values()))


def support_scope(cli, plan):
    scope = checked(cli.support_plan, cli.support_plan_sha256)
    archive = checked(cli.support_baseline, scope['outcome_evidence']['sha256'])
    if ((scope['protocol'], scope['task'], scope['formal']) != ('m-owodb', 2, False)
            or scope['frozen_readout_plan']['sha256'] != cli.plan_sha256
            or scope['checkpoint'] != plan['frozen_checkpoint'] or scope['budget'] != plan['budget']
            or archive['plan_sha256'] != cli.plan_sha256 or not archive['gate_passed']):
        raise ValueError('Changed registered quality support scope')
    return scope['gate'], archive['panels']


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'scoring-plan', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('plan-sha256', 'scoring-plan-sha256'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--support-plan', type=Path)
    parser.add_argument('--support-plan-sha256')
    parser.add_argument('--support-baseline', type=Path)
    args = parser.parse_args()
    support_args = (args.support_plan, args.support_plan_sha256, args.support_baseline)
    if any(support_args) and not all(support_args):
        parser.error('Quality-support attribution requires the registered plan, digest and baseline')
    plan = checked(args.plan, args.plan_sha256)
    quality_scope = support_scope(args, plan) if args.support_plan else None
    scoring = checked(args.scoring_plan, args.scoring_plan_sha256)
    sealed = checked(**plan['sealed_panels'])
    trained = checked(**plan['training_receipt'])
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], budget['optimizer_updates'],
         budget['effective_batch'], budget['rtx3090_count']) != ('m-owodb', 2, False, 0, 1, 1)
            or trained['plan_sha256'] != args.scoring_plan_sha256 or trained['formal']
            or trained['heldout_evaluations'] or trained['author_test_evaluations']
            or plan['frozen_checkpoint'] != trained['endpoints']['increment']
            or sealed['state'] != 'complete' or sealed['formal'] or not sealed['final_seal'] or not sealed['content_disjoint']
            or set(sealed['folds']) != {'panel-a', 'panel-b'}):
        raise ValueError('Expected the registered sealed panels and completed fit-only M control')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != trained['extension_sha256']:
        raise ValueError('Use the registered repository CUDA extension')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not gpu.startswith('GPU-') or ',' in gpu or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use one admitted RTX 3090 by UUID')
    manifest_ref = scoring['data_manifest']
    manifest = checked(**manifest_ref)
    current = set(manifest['stages'][1]['classes'])
    if ((manifest['schema_version'], manifest['protocol'], manifest['evaluation']['ap_mode'],
         manifest['evaluation']['iou_threshold']) != (3, 'm-owodb', 'integral', .50)
            or current != set(sealed['current_class_ids'])):
        raise ValueError('Changed M author release or Current category IDs')
    root = resolve_image_root(Path(manifest_ref['path']).resolve(), manifest)
    checkpoint = plan['frozen_checkpoint']
    weight = Path(checkpoint['checkpoint'])
    if checkpoint['epoch'] != 5 or file_sha256(weight) != checkpoint['sha256']:
        raise ValueError('Changed frozen round-6 increment checkpoint')
    if sum(row['images'] for row in sealed['folds'].values()) != budget['maximum_model_forwards']:
        raise ValueError('Sealed panel size changed')

    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        destination = args.output / 'comparison.json'
        if destination.exists():
            raise FileExistsError(destination)
        device = torch.device('cuda:0')
        model, _ = load_detector(None, weight, device)
        model.eval()
        if model.detr.transformer.decoder.num_layers != 6:
            raise ValueError('Changed decoder depth')
        reports, forwards = {}, 0
        for tag, fold in sealed['folds'].items():
            panel = checked(fold['path'], fold['sha256'])
            refs = fold['sources_and_fingerprints']
            if (len(panel['images']) != fold['images']
                    or {image['owod_source_id'] for image in panel['images']} != refs.keys()
                    or {ann['category_id'] for ann in panel['annotations']} - current
                    or any(file_sha256(root / row['file_name']) != refs[row['owod_source_id']] for row in panel['images'])):
                raise ValueError(f'Changed sealed cohort: {tag}')
            targets = {ann['id'] for ann in panel['annotations'] if ordinary(ann)}
            support = {} if quality_scope else None
            rows, count = trace_panel(model, fold['path'], root, current, device, support)
            summary = summarize(rows)
            if rows.keys() != targets or any(summary[size]['targets'] != fold['ordinary_counts'][size] for size in SIZES):
                raise ValueError(f'Changed sealed Current targets or size bins: {tag}')
            report = args.output / f'{tag}.json'
            details = dict(targets=rows, sizes=summary)
            if quality_scope:
                details['quality_support'] = support
                details['quality_support_totals'] = support_report(summary, rows, support, quality_scope[1][tag])
            write_json(report, details)
            reports[tag] = dict(path=str(report), sha256=file_sha256(report), sizes=summary)
            if quality_scope:
                reports[tag]['quality_support'] = details['quality_support_totals']
            forwards += count
        if forwards != budget['maximum_model_forwards']:
            raise ValueError('Unexpected frozen forward count')
        if quality_scope:
            gate, _ = quality_scope
            totals = [entry['quality_support'] for entry in reports.values()]
            decisions = [field for field in ('native_quality_supported', 'native_quality_unsupported') if all(
                row['primary_targets'] >= gate['minimum_primary_targets_per_panel']
                and row[field] >= gate['majority_margin'] * row['primary_targets'] for row in totals)]
            write_json(destination, dict(state='complete', formal=False, optimizer_updates=0, detector_forwards=forwards,
                                         plan_sha256=args.support_plan_sha256, detector_checkpoint_sha256=checkpoint['sha256'],
                                         decisions=decisions, panels=reports))
            return
        gate = plan['gate']
        minimum = gate['minimum_misses_per_primary_stratum_per_panel']
        for entry in reports.values():
            small, other = (entry['sizes'][key] for key in ('small', 'medium_or_large'))
            entry['gate_passed'] = (min(small['misses'], other['misses']) >= minimum
                                    and small['dense'] <= gate['dense_small_max'] * small['misses']
                                    and other['dense'] >= gate['dense_medium_or_large_min'] * other['misses'])
        write_json(destination, dict(state='complete', formal=False, optimizer_updates=0, detector_forwards=forwards,
                                     plan_sha256=args.plan_sha256, scoring_plan_sha256=args.scoring_plan_sha256,
                                     detector_checkpoint_sha256=checkpoint['sha256'], panels=reports,
                                     gate_passed=all(row['gate_passed'] for row in reports.values())))


if __name__ == '__main__':
    main()
