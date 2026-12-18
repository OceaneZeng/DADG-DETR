"""Trace native encoder proposals through both frozen formal M Task 2 endpoints."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.graph_local.discovery import build_discovery_postprocessor
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified, voc_boxes
from tools.owod.protocol import read_json, resolve_image_root
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


def prepare(plan):
    fit = plan['fit_source']
    inputs = fit['inputs']
    manifest_path = verified(inputs['manifest']).resolve()
    manifest = read_json(manifest_path)
    receipt = read_json(verified(inputs['materialization']))
    if (manifest['schema_version'], manifest['protocol'], receipt['state'], receipt['plan_sha256']) != (
            3, 'm-owodb', 'complete', fit['roster_plan_sha256']):
        raise ValueError('M Task 2 fit source changed')
    role = receipt['cohorts']['increment-fit']
    path = verified(inputs['increment_fit'])
    dataset = build_calibration_dataset(resolve_image_root(manifest_path, manifest), path)
    stage = manifest['stages'][1]
    if (role['sha256'] != inputs['increment_fit']['sha256'] or role['images'] != len(dataset)
            or {row['category_id'] for row in dataset.coco.anns.values()} != set(stage['classes'])):
        raise ValueError('Fit categories or materialized data changed')
    positions = {dataset.coco.imgs[image_id]['owod_source_id']: i for i, image_id in enumerate(dataset.ids)}
    sources = {source for ids in fit['source_ids'].values() for source in ids}
    if (set(fit['source_ids']) != {'fit-a', 'fit-b'} or any(len(ids) != 256 for ids in fit['source_ids'].values())
            or len(sources) != 512 or sources & set(manifest['evaluation']['image_source_ids'])):
        raise ValueError('Expected two frozen disjoint fit halves')
    # The materializer writes image digests in source-file order.
    for row, digest in zip(dataset.coco.dataset['images'], role['image_sha256'], strict=True):
        if row['owod_source_id'] in sources:
            verified(dict(path=Path(dataset.root) / row['file_name'], sha256=digest))
    cohorts = {tag: Subset(dataset, [positions[source] for source in ids]) for tag, ids in fit['source_ids'].items()}
    endpoints = {}
    for name, entry in plan['endpoints'].items():
        args = Namespace(**read_json(verified(entry['config'])))
        phase = 'increment' if name == 'increment_round50' else 'finetune'
        if (args.owod_protocol != 'm-owodb' or args.owod_stage != 1 or args.owod_phase != phase
                or args.owod_current_class_ids != stage['classes'] or args.owod_known_class_ids != stage['active_classes']
                or args.owod_manifest_sha256 != inputs['manifest']['sha256'] or args.owod_max_detections != 50
                or args.lightweight or not args.aux_loss):
            raise ValueError(f'Changed formal endpoint profile: {name}')
        endpoints[name] = (verified(entry['checkpoint']), args)
    if set(endpoints) != {'increment_round50', 'finetune_round20'}:
        raise ValueError('Expected the increment and balanced-finetune endpoints')
    return dataset, cohorts, endpoints


def decoder_loss_stage(hits):
    """Return the first layer in the final uninterrupted loss of the same box."""
    successful = np.flatnonzero(hits)
    return int(successful[-1]) + 2 if len(successful) else 1


@torch.inference_mode()
def observe(model, post, dataset, cohort, device):
    results = []
    for step, (samples, targets) in enumerate(DataLoader(cohort, batch_size=1, collate_fn=collate_fn), 1):
        target = targets[0]
        image_id = int(target['image_id'])
        size = target['orig_size'].view(1, 2).to(device)
        h, w = size[0].tolist()
        output = model(samples.to(device))
        geometry = output['geometry']
        live = torch.where(geometry['active'][0])[0]
        cells = geometry['chosen'][0, live]
        units = size.new_tensor([w, h, w, h])
        layers = [*output['aux_outputs'], output]
        if len(layers) != 6 or not geometry['valid'][0, cells].all() or len(cells.unique()) != len(cells):
            raise ValueError('Changed native decoding slots or layer count')
        encoder = voc_boxes(box_cxcywh_to_xyxy(geometry['boxes'][0, cells]) * units)
        boxes = [voc_boxes(box_cxcywh_to_xyxy(layer['pred_boxes'][0]) * units) for layer in layers]
        emitted = post(output, size, include_top_indices=True)[0]
        emitted_slots = (emitted['top_indices'] // (len(post.known_ids) + 1)).cpu().numpy()
        emitted_labels = emitted['labels'].cpu().numpy()
        if len(emitted_slots) != 50 or emitted_slots.max() >= len(boxes[-1]):
            raise ValueError('Changed native joint Top-50 identity')
        live = live.cpu().numpy()
        for ann in dataset.coco.imgToAnns[image_id]:
            if any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                continue
            truth = np.asarray(ann['voc_bbox'])
            initial = overlaps(truth, encoder)
            hits = np.asarray([overlaps(truth, layer) > .50 for layer in boxes])
            row = dict(annotation_id=ann['id'], image_id=image_id, category=ann['category_id'],
                       encoder_hit=bool((initial > .50).any()), all_query_hits=hits.any(1).tolist(),
                       typed_top50=bool((hits[-1, emitted_slots] & (emitted_labels == ann['category_id'])).any()))
            if row['encoder_hit']:
                index = int(initial.argmax())
                slot = int(live[index])
                slot_hits = hits[:, slot]
                row.update(cell=int(cells[index]), slot=slot, same_slot_hits=slot_hits.tolist(),
                           same_slot_typed_top50=bool(slot_hits[-1] and ((emitted_slots == slot) &
                                                           (emitted_labels == ann['category_id'])).any()),
                           first_loss_stage=decoder_loss_stage(slot_hits) if not slot_hits[-1] else None,
                           recovered_after_loss=bool((~slot_hits[:-1] & slot_hits[1:]).any()))
            results.append(row)
        if step == 1 or step % 64 == 0:
            print(f'Inference {step}/{len(cohort)} batches', flush=True)
    lost = [row for row in results if row['encoder_hit'] and not row['all_query_hits'][-1]]
    stages = Counter(row['first_loss_stage'] for row in lost)
    return dict(images=len(cohort), objects=len(results), encoder_hits=sum(row['encoder_hit'] for row in results),
                all_query_final_hits=sum(row['all_query_hits'][-1] for row in results),
                recovered_same_slot=sum(row.get('recovered_after_loss', False) for row in results),
                typed_top50=sum(row['typed_top50'] for row in results), final_misses=len(lost),
                persistent_loss_stages=dict(stages), classes_by_loss_stage={stage: sorted({row['category'] for row in lost
                    if row['first_loss_stage'] == stage}) for stage in stages}, targets=results)


def lost_targets(rank_plan):
    selected = {}
    for tag, expected in rank_plan['cohorts'].items():
        panels = []
        for endpoint in ('increment_round50', 'finetune_round20'):
            rows = read_json(verified(rank_plan['reports'][endpoint][tag]))['targets']
            indexed = {(row['image_id'], row['annotation_id'], row['category']): row for row in rows}
            if len(indexed) != len(rows):
                raise ValueError(f'Duplicate target identities in {endpoint} {tag}')
            panels.append(indexed)
        increment, finetune = panels
        if increment.keys() != finetune.keys():
            raise ValueError(f'Endpoint rosters disagree for {tag}')
        images = {}
        for (image, instance, category), before in increment.items():
            after = finetune[image, instance, category]
            if before['typed_top50'] and not after['typed_top50'] and after['all_query_hits'][-1]:
                images.setdefault(image, {})[instance] = category
        if (len(images), sum(map(len, images.values()))) != (expected['images'], expected['targets']):
            raise ValueError(f'Changed frozen readout roster for {tag}')
        selected[tag] = images
    return selected


@torch.inference_mode()
def observe_top50(model, post, dataset, cohort, images, expected_admission, device):
    positions = [pos for pos in cohort.indices if dataset.ids[pos] in images]
    if len(positions) != len(images):
        raise ValueError('Loss roster contains images outside its frozen fit half')
    results = []
    loader = DataLoader(Subset(dataset, positions), batch_size=1, collate_fn=collate_fn)
    for step, (samples, targets) in enumerate(loader, 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].view(1, 2).to(device)
        h, w = size[0].tolist()
        output = model(samples.to(device))
        boxes = voc_boxes(box_cxcywh_to_xyxy(output['pred_boxes'][0]) * size.new_tensor([w, h, w, h]))
        scores, labels, _ = post.candidate_scores(output)
        scores = scores[0]
        labels = labels.tolist()
        emitted = post(output, size, include_top_indices=True)[0]
        slots = (emitted['top_indices'] // len(labels)).cpu().numpy()
        emitted_labels = emitted['labels'].cpu().numpy()
        cutoff = emitted['scores'][-1]
        logits = output['pred_logits'][0][:, post.known_ids]
        objectness = output['pred_objectness'][0].sigmoid()
        for instance, category in sorted(images[image_id].items()):
            ann = dataset.coco.anns[instance]
            if ann['image_id'] != image_id or ann['category_id'] != category or category not in post.known_ids:
                raise ValueError(f'Changed target identity for annotation {instance}')
            ious = overlaps(np.asarray(ann['voc_bbox']), boxes)
            hit = ious > .50
            admitted = bool((hit[slots] & (emitted_labels == category)).any())
            if not hit.any() or admitted != expected_admission:
                raise ValueError(f'Frozen geometry or native admission did not reproduce for {instance}')
            column = labels.index(category)
            matching = torch.as_tensor(np.flatnonzero(hit), device=device)
            best_index = scores[matching, column].argmax()
            best_slot = matching[best_index]
            best_score = scores[best_slot, column]
            local_rank = (logits[matching] > logits[matching, column, None]).sum(dim=-1) + 1
            results.append(dict(
                annotation_id=instance, image_id=image_id, category=category, correct_top50=admitted,
                eligible_queries=len(matching), best_local_class_rank=int(local_rank.min()),
                best_native_query_class_rank=int(local_rank[best_index]), best_native_iou=float(ious[int(best_slot)]),
                best_native_class_probability=float(logits[best_slot, column].sigmoid()),
                best_native_objectness=float(objectness[best_slot]), best_native_score=float(best_score),
                cutoff_score=float(cutoff), margin_to_top50=float(best_score - cutoff),
                joint_rank_first=1 + int((scores > best_score).sum()), joint_rank_last=int((scores >= best_score).sum())))
        if step == 1 or step == len(loader):
            print(f'Inference {step}/{len(loader)} batches', flush=True)
    return results


def run_top50_readout(work, rank_plan, dataset, cohorts, endpoints, output):
    images = lost_targets(rank_plan)
    if set(images) != set(cohorts) or 2 * sum(map(len, images.values())) != rank_plan['model_forwards']:
        raise ValueError('Changed Top-50 score readout budget')
    device = torch.device('cuda:0')
    work['endpoints'] = {}
    for name, (checkpoint, config) in endpoints.items():
        if config.discovery_scoring != 'focal' or getattr(config, 'task2_protected_refill', False):
            raise ValueError('Expected focal scores and native joint Top-50 at both endpoints')
        model, _ = load_detector(None, checkpoint, device)
        model.eval()
        post = build_discovery_postprocessor(config)
        for tag, cohort in cohorts.items():
            print(f'{name} {tag}', flush=True)
            rows = observe_top50(model, post, dataset, cohort, images[tag], name == 'increment_round50', device)
            if len(rows) != rank_plan['cohorts'][tag]['targets']:
                raise ValueError(f'Incomplete score readout for {name} {tag}')
            write_json(output / f'{name}-{tag}.json', rows)
            work['endpoints'].setdefault(name, {})[tag] = dict(
                targets=len(rows), images=len(images[tag]), local_class_rank_one=sum(r['best_local_class_rank'] == 1 for r in rows))
            work['model_forwards'] += len(images[tag])
        del model


def main(*, source_commit):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 2, False):
        raise ValueError('Expected the registered read-only M Task 2 trace')
    rank_plan = plan if plan.get('scope') == 'typed_top50_score_readout' else None
    if rank_plan is not None:
        if rank_plan['optimizer_updates'] != 0:
            raise ValueError('Top-50 score readout does not permit updates')
        plan = read_json(verified(rank_plan['trace_plan']))
    budget = plan['budget']
    if budget['model_forwards'] != 1024 or budget['optimizer_updates'] != 0:
        raise ValueError('Changed frozen forward budget')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['fit_source']['inputs']['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified repository CUDA extension')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not args.preflight and (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
                               or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use a verified idle RTX 3090 by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        destination = args.output / ('preflight.json' if args.preflight else 'comparison.json')
        if destination.exists():
            raise FileExistsError(destination)
        dataset, cohorts, endpoints = prepare(plan)
        work = dict(state='complete', commit=source_commit, plan_sha256=args.plan_sha256, model_forwards=0,
                    optimizer_updates=0, formal=False, cohort_counts={tag: len(group) for tag, group in cohorts.items()})
        if rank_plan is not None:
            if args.preflight:
                work['readout_cohorts'] = {tag: len(images) for tag, images in lost_targets(rank_plan).items()}
            else:
                run_top50_readout(work, rank_plan, dataset, cohorts, endpoints, args.output)
        elif not args.preflight:
            device = torch.device('cuda:0')
            all_reports = {}
            for name, (checkpoint, config) in endpoints.items():
                model, _ = load_detector(None, checkpoint, device)
                model.eval()
                post = build_discovery_postprocessor(config)
                for tag, cohort in cohorts.items():
                    print(f'{name} {tag}', flush=True)
                    report = observe(model, post, dataset, cohort, device)
                    write_json(args.output / f'{name}-{tag}.json', report)
                    all_reports.setdefault(name, {})[tag] = {k: v for k, v in report.items() if k != 'targets'}
                    work['model_forwards'] += report['images']
                del model
            finished = all_reports['finetune_round20']
            common = [stage for stage in range(1, 7) if all(r['persistent_loss_stages'].get(stage, 0) >= 20 and
                      r['persistent_loss_stages'].get(stage, 0) * 2 >= r['final_misses'] for r in finished.values())]
            work.update(endpoints=all_reports, common_loss_stages=common, passed=bool(common))
        write_json(destination, work)


if __name__ == '__main__':
    import subprocess

    main(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
