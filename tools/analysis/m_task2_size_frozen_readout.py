"""Trace size-specific geometry on the sealed M Task 2 Current panels."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.analysis.m_task2_size_capacity import SIZES, box_size
from tools.owod.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.prepare_m_task2_score_holdout import ordinary
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json
from tools.owod.trace_s_task1_proxy_geometry import STAGES, dense_target_trace, layer_boxes


@torch.inference_mode()
def trace_panel(model, path, root, current, device):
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


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'scoring-plan', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('plan-sha256', 'scoring-plan-sha256'):
        parser.add_argument(f'--{name}', required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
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
            rows, count = trace_panel(model, fold['path'], root, current, device)
            summary = summarize(rows)
            if rows.keys() != targets or any(summary[size]['targets'] != fold['ordinary_counts'][size] for size in SIZES):
                raise ValueError(f'Changed sealed Current targets or size bins: {tag}')
            report = args.output / f'{tag}.json'
            write_json(report, dict(targets=rows, sizes=summary))
            reports[tag] = dict(path=str(report), sha256=file_sha256(report), sizes=summary)
            forwards += count
        if forwards != budget['maximum_model_forwards']:
            raise ValueError('Unexpected frozen forward count')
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
