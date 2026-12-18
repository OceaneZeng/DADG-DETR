"""Trace the frozen M Task 1 author sample without changing predictions."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
import os
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.graph_local.discovery import build_discovery_postprocessor
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.run_s_task1_proposal_stages import stage_boxes
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


STAGES = ('dense', 'shortlist', 'selected', 'decoder1', 'decoder2', 'decoder3', 'decoder4', 'decoder5', 'final')
GAPS = ('no_dense_box', 'outside_shortlist', 'outside_selected', 'selected_then_missing')


def author_boxes(boxes, size):
    height, width = size
    scale = torch.stack((width, height, width, height))
    xyxy = (box_cxcywh_to_xyxy(boxes) * scale).cpu().tolist()
    return np.asarray([voc_prediction_box(box) for box in xyxy], dtype=np.float64)


@torch.inference_mode()
def trace(model, post, loader, expected_batches, native_archive, is_target, *, require_exact_native=False):
    rows, predictions = [], {}
    parity = Counter()
    max_error = Counter()
    total_targets = 0
    proposal = model.detr.transformer.instance_proposals
    if proposal.rank_within_level or proposal.match_encoder_counts or proposal.shortlist_multiplier != 12:
        raise ValueError('The formal model no longer uses the registered native shortlist')
    for step, ((samples, targets), expected) in enumerate(zip(loader, expected_batches, strict=True), 1):
        image_ids = [int(row['image_id']) for row in targets]
        if image_ids != expected['image_ids']:
            raise ValueError(f'Changed historical batch identity: {image_ids}')
        sizes = torch.stack([row['orig_size'] for row in targets]).cuda()
        output = model(samples.to('cuda'))
        if require_exact_native:
            geometry = output['geometry']
            boxes = [geometry['boxes'][geometry['valid']], output['pred_boxes'],
                     *(layer['pred_boxes'] for layer in output['aux_outputs'])]
            if any(not value.isfinite().all() for value in boxes):
                raise ValueError(f'Nonfinite geometry for {image_ids}')
        batch_predictions = post(output, sizes)
        for i, image_id in enumerate(image_ids):
            pred = {key: batch_predictions[i][key].cpu() for key in ('boxes', 'scores', 'labels')}
            ref = native_archive[image_id]
            if require_exact_native and any(not torch.equal(value, ref[key]) for key, value in pred.items()):
                raise ValueError(f'Native Top-50 parity failed for image {image_id}')
            parity['same_labels_in_order'] += torch.equal(pred['labels'], ref['labels'])
            parity['same_quantized_scores'] += torch.equal(
                (pred['scores'] * 1000).round(), (ref['scores'] * 1000).round())
            for key in ('scores', 'boxes'):
                max_error[key] = max(max_error[key], (pred[key] - ref[key]).abs().max().item())
            predictions[image_id] = pred
            anns = [ann for ann in loader.dataset.coco.imgToAnns[image_id] if is_target(ann)]
            total_targets += len(anns)
            final = author_boxes(output['pred_boxes'][i], sizes[i])
            missing = [ann for ann in anns if not (overlaps(np.asarray(ann['voc_bbox']), final) > .5).any()]
            if not missing:
                continue
            stages = stage_boxes(output, i, proposal.shortlist_multiplier)
            geometry = {name: author_boxes(stages[name], sizes[i]) for name in STAGES if name != 'final'}
            for ann in missing:
                truth = np.asarray(ann['voc_bbox'])
                best = {name: float(overlaps(truth, boxes).max(initial=0.))
                        for name, boxes in {**geometry, 'final': final}.items()}
                if best['shortlist'] > best['dense'] or best['selected'] > best['shortlist'] or best['final'] > .5:
                    raise ValueError('Proposal subsets do not preserve the expected coverage hierarchy')
                capacities = [best[name] > .5 for name in ('dense', 'shortlist', 'selected')]
                gap = GAPS[next((i for i, yes in enumerate(capacities) if not yes), len(capacities))]
                earlier_layers = [n for n in range(1, 6) if best[f'decoder{n}'] > .5]
                same_seed_query = False
                if capacities[-1]:
                    active = output['geometry']['active'][i].nonzero(as_tuple=True)[0].tolist()
                    seeded = overlaps(truth, geometry['selected']) > .5
                    for layer in earlier_layers:
                        hits = overlaps(truth, geometry[f'decoder{layer}']) > .5
                        same_seed_query |= any(bool(hit) and bool(hits[q]) for q, hit in zip(active, seeded, strict=True))
                area = ann['area']
                size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
                rows.append(dict(image_id=image_id, annotation_id=ann['id'], category=ann['category_id'],
                                 size=size, first_gap=gap, max_iou=best, earlier_layers=earlier_layers,
                                 qualifying_seed_query_reached_earlier_layer=same_seed_query))
        if step == 1 or step % 64 == 0 or step == len(loader):
            print(f'Inference {step}/{len(loader)} batches', flush=True)
    return rows, predictions, total_targets, dict(counts=parity, max_error=max_error)


def run(plan, *, preflight):
    manifest_path = verified(plan['manifest']).resolve()
    manifest, files = stage_files(manifest_path, 0)
    old = read_json(verified(plan['original_sample']))
    reference = read_json(verified(plan['original_report']))
    checkpoint = verified(plan['checkpoint'])
    settings = Namespace(**read_json(verified(plan['config'])))
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256']))
    if (manifest['protocol'] != 'm-owodb' or not old['read_only'] or not reference['read_only']
            or old['checkpoint_sha256'] != plan['checkpoint']['sha256']
            or old['manifest_sha256'] != plan['manifest']['sha256']
            or file_sha256(files['full_val']) != old['full_val_sha256']
            or reference['plan_sha256'] != plan['original_sample']['sha256']
            or extension.resolve().parent != Path.cwd()):
        raise ValueError('Changed author attribution sample, model, manifest or runtime')
    device = torch.device('cpu' if preflight else 'cuda:0')
    model, _ = load_detector(settings, checkpoint, device)
    model.eval()
    post = build_discovery_postprocessor(settings)
    known = manifest['stages'][0]['classes']
    if model.known_ids != known or post.known_ids != known or post.max_detections != 50 or post.scoring != 'focal':
        raise ValueError('Changed original M focal Top-50')
    data = build_calibration_dataset(resolve_image_root(manifest_path, manifest), files['full_val'],
                                     lightweight=getattr(settings, 'lightweight', False))
    batches = [batch for rank in ('0', '1') for batch in old['batches'][rank]]
    ids = [image_id for batch in batches for image_id in batch['image_ids']]
    if len(ids) != 512 or len(set(ids)) != 512 or any(len(batch['indices']) != 2 for batch in batches):
        raise ValueError('Changed batch size or archived image count')
    archive = torch.load(verified(plan['archived_predictions']), map_location='cpu', weights_only=True)
    specification = dict(manifest['evaluation'], image_source_ids=old['sampled_author_sequence'])
    view = SimpleNamespace(imgs={image: data.coco.imgs[image] for image in ids},
                           imgToAnns={image: data.coco.imgToAnns[image] for image in ids})
    if preflight:
        for batch in batches:
            if [data.ids[index] for index in batch['indices']] != batch['image_ids']:
                raise ValueError('The registered loader no longer preserves the original batch order')
        predictions = {image: archive['native'][image] for image in ids}
        metrics = evaluate_author_benchmark(predictions, view, known, [], known, specification)
        return dict(state='complete', formal=False, protocol='m-owodb', task=1,
                    images=len(ids), batches=len(batches), author_rows=len(old['sampled_author_sequence']),
                    model_forwards=0, optimizer_updates=0, archived_native_sample_metrics=metrics,
                    historical_sample_known_ap50=reference['metrics']['known_ap50'],
                    original_missing_targets=reference['known_target_attribution']['no_final_box'])
    loader = DataLoader(data, batch_sampler=[b['indices'] for b in batches], collate_fn=collate_fn, num_workers=2)
    def is_target(ann):
        return ann['category_id'] in known and not ann.get('difficult')

    rows, predictions, total, parity = trace(model, post, loader, batches, archive['native'], is_target)
    metrics = evaluate_author_benchmark(predictions, view, known, [], known, specification)
    by_class = Counter(row['category'] for row in rows)
    old_by_class = {int(category): stats['no_final_box'] for category, stats in reference['by_class_attribution'].items()
                    if stats.get('no_final_box')}
    count_reproduced = total == reference['unique_known_targets'] and by_class == old_by_class
    sizes = defaultdict(Counter)
    for row in rows:
        sizes[row['size']][row['first_gap']] += 1
    return dict(state='complete', formal=False, protocol='m-owodb', task=1, scope='read_only_author_attribution',
                images=len(ids), original_missing_targets=reference['known_target_attribution']['no_final_box'],
                known_targets=total, missing_targets=len(rows), class_counts_reproduced=count_reproduced,
                historical_target_ids_available=False, model_forwards=len(batches), optimizer_updates=0,
                first_gaps=dict(Counter(row['first_gap'] for row in rows)), first_gaps_by_size=dict(sizes),
                earlier_decoder_coverage=sum(bool(row['earlier_layers']) for row in rows),
                qualifying_seed_query_reached_earlier_layer=sum(row['qualifying_seed_query_reached_earlier_layer'] for row in rows),
                by_class=by_class, parity_with_archived_native=parity, native_sample_metrics=metrics, rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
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
            raise ValueError('Trace requires the corresponding sealed preflight result')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one admitted RTX 3090 by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('preflight.json' if args.preflight else 'comparison.json')
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        report = run(plan, preflight=args.preflight)
        report.update(plan_sha256=args.plan_sha256, gpu_uuid=uuid or None)
        write_json(path, report)


if __name__ == '__main__':
    main()
