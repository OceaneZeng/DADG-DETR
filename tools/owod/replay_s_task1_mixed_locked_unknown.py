"""Compare the locked unknown selector on sealed mixed-source S Task 1 panels."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from datasets.samplers import DistributedSampler
from models.graph_local.discovery import build
from models.graph_local.routed_adapter import install_specs
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root, stage_files
from tools.owod.reevaluate_m_task1_locked_unknown import PREDICTION_FIELDS, select_locked_unknown
from tools.owod.run_s_task1_fresh_reference import atomic_torch_save, checked_cohort
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy, box_iou
from util.misc import collate_fn


def select_native_representative_refill(post, values, size, visible, canonical):
    indexed = post(values, size.reshape(1, 2), include_top_indices=True)[0]
    probabilities, categories, raw = post.candidate_scores(values)
    top = indexed['top_indices']
    if (categories.tolist() != [*visible, 91] or top.numel() != 50
            or not torch.equal(indexed['scores'], probabilities.flatten()[top])
            or any(not torch.equal(indexed[key], canonical[key]) for key in PREDICTION_FIELDS)):
        raise ValueError('Expected exact native focal Top-50 output')
    native = {key: canonical[key].detach().cpu() for key in PREDICTION_FIELDS}
    unknown = native['labels'] == 91
    native_ids = (top[indexed['labels'] == 91] // categories.numel()).tolist()
    quality, raw = values['geometry_quality'][0], raw[0]
    if quality.shape != raw.shape or not torch.isfinite(quality).all() or not ((quality >= 0) & (quality <= 1)).all():
        raise ValueError('Invalid localization quality for representative refill')
    ranking = (raw * quality).argsort(descending=True, stable=True).tolist()
    raw = raw.cpu()
    if not torch.equal(native['scores'][unknown], raw[native_ids]):
        raise ValueError('The native unknown scores changed')

    decoder = values['pred_boxes'][0]
    normalized = box_cxcywh_to_xyxy(decoder.cpu())
    conflicts = box_iou(normalized, normalized)[0].numpy() > .5
    representatives, redundant = [], []
    for query in native_ids:
        if conflicts[query, representatives].any():
            redundant.append(query)
        else:
            representatives.append(query)
    occupied = set(native_ids)
    refills = []
    for query in ranking:
        if len(refills) == len(redundant):
            break
        if query not in occupied and not conflicts[query, representatives + refills].any():
            refills.append(query)

    selection = dict(changed=len(refills), fallback=len(refills) < len(redundant),
                     native_representatives=len(representatives), redundant_native_slots=len(redundant))
    if not refills:
        return native, native, selection
    # Fill the weakest redundant slots first and keep stronger duplicates if needed.
    replaced = set(redundant[-len(refills):])
    chosen = torch.tensor([query for query in native_ids if query not in replaced] + refills)
    chosen = chosen[raw[chosen].argsort(descending=True, stable=True)]
    if len(chosen.unique()) != len(native_ids) or not set(representatives) <= set(chosen.tolist()):
        raise ValueError('Representative refill changed the quota or discarded a native representative')
    h, w = size.unbind()
    absolute = (box_cxcywh_to_xyxy(decoder) * torch.stack((w, h, w, h))).cpu()
    if not torch.equal(native['boxes'][unknown], absolute[native_ids]):
        raise ValueError('Native unknown box coordinates changed')
    candidate = {key: value.clone() for key, value in native.items()}
    candidate['scores'][unknown], candidate['boxes'][unknown] = raw[chosen], absolute[chosen]
    return native, candidate, selection


def duplicate_matches(predictions, coco, visible, threshold):
    duplicates = 0
    for image_id, predictions_for_image in predictions.items():
        proxies = [ann for ann in coco.imgToAnns[image_id] if ann['category_id'] not in visible]
        targets = [ann['voc_bbox'] for ann in proxies]
        assigned = Counter()
        for box in predictions_for_image['boxes'][predictions_for_image['labels'] == 91].tolist():
            iou = overlaps(np.asarray(voc_prediction_box(box)), targets)
            if len(iou):
                best = int(iou.argmax())
                if iou[best] > threshold and not proxies[best].get('difficult', False):
                    assigned[best] += 1
        duplicates += sum(count - 1 for count in assigned.values())
    return duplicates


def compare(predictions, dataset, visible, evaluation, selections, gate, *, score_duplicates=None):
    metrics = {arm: evaluate_author_benchmark(rows, dataset.coco, visible, [], visible, evaluation,
                                              include_current_stats=True, include_matched_ids=True)
               for arm, rows in predictions.items()}
    native, candidate = (metrics[arm] for arm in ('native', 'candidate'))
    matches = 'matched_annotation_ids'
    protected = native.keys() - {matches, 'u_recall', 'unknown_precision', 'h_score'}
    if (any(native[key] != candidate[key] for key in protected)
            or any(native[matches][label] != candidate[matches][label] for label in visible)):
        raise ValueError('The native known metrics or unknown count changed')
    before, after = set(native[matches][-1]), set(candidate[matches][-1])
    gained, lost = sorted(after - before), sorted(before - after)
    if score_duplicates is None:
        duplicates = {arm: duplicate_matches(rows, dataset.coco, visible, evaluation['iou_threshold'])
                      for arm, rows in predictions.items()}
    else:
        duplicates = {}
        for arm, rows in predictions.items():
            duplicates[arm], assigned = score_duplicates(rows, dataset.coco, set(visible), evaluation)
            if assigned != metrics[arm][matches][-1]:
                raise ValueError(f'Duplicate counting differs from the VOC assignments on {arm}')
    checks = dict(native_known_ap50=native['known_ap50'] >= gate['minimum_native_known_ap50'],
                  native_proxy_recall=native['u_recall'] > 0,
                  net_proxy_matches=len(after) - len(before) >= gate['minimum_net_proxy_matches'],
                  proxy_recall=candidate['u_recall'] > native['u_recall'],
                  unknown_precision=candidate['unknown_precision'] > native['unknown_precision'],
                  duplicates=duplicates['candidate'] <= duplicates['native'])
    return dict(metrics=metrics, checks=checks, passed=all(checks.values()), duplicates=duplicates,
                proxy_matches=dict(native=len(before), candidate=len(after)), gained=gained, lost=lost,
                gained_by_class=dict(Counter(dataset.coco.anns[ann]['category_id'] for ann in gained)),
                lost_by_class=dict(Counter(dataset.coco.anns[ann]['category_id'] for ann in lost)),
                fallback_images=sum(row['fallback'] for row in selections.values()), selections=selections)


def prepare_panels(plan):
    manifest = checked(**plan['manifest'])
    seal = checked(**plan['seal'])
    receipt = checked(**plan['fit_materialization'])
    rosters = checked(**plan['rosters'])
    if ((manifest['schema_version'], manifest['protocol'], seal['state'], seal['byte_sealed'])
            != (3, 's-owodb', 'complete', True) or seal['witness_images'] != 1024
            or receipt['plan_sha256'] != plan['rosters']['sha256'] or set(seal['folds']) != set(plan['folds'])):
        raise ValueError('Expected the two fixed S Task 1 fold seals')
    root = resolve_image_root(Path(plan['manifest']['path']).resolve(), manifest)
    released = set(manifest['stages'][0]['classes'])
    fit_sources, fit_hashes, used_sources, used_hashes = set(), set(), set(), set()
    for fold in plan['folds']:
        fit = receipt['folds'][f'{fold}/fit']
        source = checked(fit['path'], fit['sha256'])
        known = set(rosters['folds'][fold]['visible'])
        if ({ann['category_id'] for ann in source['annotations']} != known
                or len(source['images']) != fit['images'] or fit['images'] != 12288):
            raise ValueError(f'Changed training role for {fold}')
        fit_sources.update(row['owod_source_id'] for row in source['images'])
        fit_hashes.update(fit['image_sha256'])
    panels = {}
    for fold, entry in seal['folds'].items():
        sources, hashes = set(entry['source_ids']), set(entry['image_sha256'])
        if (len(sources) != 512 or len(hashes) != 512 or sources & (fit_sources | used_sources)
                or hashes & (fit_hashes | used_hashes) or sources & set(manifest['evaluation']['image_source_ids'])):
            raise ValueError(f'The sealed panel for {fold} overlaps an excluded identity or fingerprint')
        path, source = checked_cohort(entry, root, entry)
        if not {ann['category_id'] for ann in source['annotations']} <= released:
            raise ValueError(f'Unreleased category on {fold}')
        dataset = build_calibration_dataset(root, path, lightweight=True)
        if dataset.ids != entry['image_ids']:
            raise ValueError(f'The dataset order changed for {fold}')
        panels[fold] = (dataset, entry, rosters['folds'][fold]['visible'])
        used_sources.update(sources)
        used_hashes.update(hashes)
    return panels


def prepare_model(plan, fold, visible, device):
    ref = plan['folds'][fold]
    reference = checked(**ref['comparison'])
    args = Namespace(**checked(**ref['settings']))
    if (reference['state'] != 'complete' or not reference['passed'] or reference['formal']
            or reference['checkpoint_sha256'] != ref['checkpoint']['sha256']
            or reference['args_sha256'] != ref['settings']['sha256']
            or reference['commit'] != plan['reference_commit'] or reference['fold'] != fold
            or reference['plan_sha256'] != plan['reference_plan_sha256']
            or args.owod_manifest_sha256 != plan['manifest']['sha256']
            or args.owod_known_class_ids != visible or args.owod_current_class_ids != visible
            or args.owod_previous_class_ids or args.owod_stage != 0 or args.owod_protocol != 's-owodb'
            or args.owod_phase != 'increment' or args.owod_evaluation['ap_mode'] != 'voc2007_11point'
            or args.owod_evaluation['iou_threshold'] != .5):
        raise ValueError(f'Unexpected archived detector or score contract on {fold}')
    checkpoint = Path(ref['checkpoint']['path'])
    if file_sha256(checkpoint) != ref['checkpoint']['sha256']:
        raise ValueError(f'Changed detector weights on {fold}')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    expected = dict(fold=fold, args_sha256=ref['settings']['sha256'], commit=plan['reference_commit'],
                    plan_sha256=plan['reference_plan_sha256'])
    if not state['diagnostic_only'] or state['rounds_done'] != 4 or state['identity'] != expected:
        raise ValueError(f'The checkpoint lineage changed on {fold}')
    args.device = str(device)
    model, _, processors = build(args)
    model.load_state_dict(state['model'], strict=True)
    post = processors['bbox']
    if (model.known_ids != visible or post.known_ids != visible or post.max_detections != 50
            or post.scoring != 'focal' or not hasattr(model.detr.transformer, 'instance_proposals')):
        raise ValueError(f'Invalid native focal postprocessor or geometry path on {fold}')
    return model.eval().to(device), post, args.owod_evaluation


@torch.inference_mode()
def score_fold(fold, model, post, dataset, entry, visible, evaluation, device, plan, selector, output,
               *, test_split='sealed_s_task1_mixed_training_source', observe=None):
    evaluation = dict(evaluation, test_split=test_split, duplicate_test_entries=0,
                      image_source_ids=entry['source_ids'])
    predictions, selections = dict(native={}, candidate={}), {}
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    for step, (samples, targets) in enumerate(loader, 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].view(1, 2).to(device)
        values = model(samples.to(device))
        if observe is not None:
            observe(image_id, values, size[0])
        canonical = post(values, size)[0]
        native, candidate, selection = selector(post, values, size[0], visible, canonical)
        known = native['labels'] != 91
        if (not torch.equal(native['labels'], candidate['labels'])
                or any(not torch.equal(native[key][known], candidate[key][known]) for key in PREDICTION_FIELDS)):
            raise ValueError('Known scores, labels, boxes or native per-image quota changed')
        predictions['native'][image_id], predictions['candidate'][image_id] = native, candidate
        selections[image_id] = selection
        if step == 1 or step % 64 == 0:
            print(f'Evaluating {fold} {step}/{len(dataset)} images', flush=True)
    if set(selections) != set(dataset.ids):
        raise ValueError(f'Incomplete fold {fold}')
    result = compare(predictions, dataset, visible, evaluation, selections, plan['gate'])
    atomic_torch_save(predictions, output / f'{fold}-predictions.pt')
    return dict(result, images=len(dataset), mixed_images=entry['mixed_images'],
                proxy_class_size_support=entry.get('proxy_class_size_support'))


def prepare_author_endpoint(plan, device):
    manifest_path = Path(plan['manifest']['path']).resolve()
    if file_sha256(manifest_path) != plan['manifest']['sha256']:
        raise ValueError('Changed registered author manifest')
    manifest, paths = stage_files(manifest_path, 0)
    settings = checked(**plan['config'])
    evaluation = manifest['evaluation']
    visible = manifest['stages'][0]['classes']
    if (manifest['protocol'] != 's-owodb' or evaluation != settings['owod_evaluation']
            or (evaluation['test_split'], evaluation['ap_mode'], evaluation['duplicate_test_entries'])
            != ('test', 'voc2007_11point', 0)
            or settings['owod_known_class_ids'] != visible or settings['owod_current_class_ids'] != visible
            or settings['owod_previous_class_ids'] or settings['owod_stage'] != 0
            or settings['owod_phase'] != 'increment' or settings['owod_protocol'] != 's-owodb'
            or settings['lightweight'] or settings['cache_mode'] or not settings['distributed']
            or (settings['batch_size'], settings['world_size']) != (2, 2)
            or settings['owod_manifest_sha256'] != plan['manifest']['sha256']
            or Path(settings['val_ann']).resolve() != paths['full_val']
            or Path(plan['annotation']['path']).resolve() != paths['full_val']
            or file_sha256(paths['full_val']) != plan['annotation']['sha256']):
        raise ValueError('Unexpected S Task 1 full author endpoint or native evaluation runtime')
    dataset = build_dataset('val', Namespace(**settings))
    sources = {dataset.coco.imgs[image]['owod_source_id'] for image in dataset.ids}
    if (len(dataset) != plan['model_forwards'] or len(sources) != len(dataset)
            or sources != set(evaluation['image_source_ids']) or len(dataset) % settings['world_size']):
        raise ValueError('Expected exactly one prediction for every registered author image')

    checkpoint = Path(plan['checkpoint']['path'])
    if file_sha256(checkpoint) != plan['checkpoint']['sha256']:
        raise ValueError('Changed frozen S Task 1 checkpoint')
    # The pinned training checkpoint includes its original argparse Namespace.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    args = state['args']
    runtime_keys = ('owod_manifest_sha256', 'owod_known_class_ids', 'owod_current_class_ids',
                    'owod_previous_class_ids', 'owod_phase', 'owod_evaluation', 'instance_mode',
                    'discovery_version', 'discovery_scoring', 'owod_max_detections', 'backbone')
    if state['epoch'] != plan['checkpoint_epoch'] or any(getattr(args, key) != settings[key] for key in runtime_keys):
        raise ValueError('Checkpoint runtime does not match the recorded round-seven configuration')
    args.device = str(device)
    model, _, processors = build(args)
    install_specs(model, getattr(args, 'graph_adapter_specs', []))
    model.load_state_dict(state['model'], strict=True)
    post = processors['bbox']
    if model.known_ids != visible or post.known_ids != visible or post.max_detections != 50 or post.scoring != 'focal':
        raise ValueError('Changed native focal Top-50 class order or scoring')
    return model.eval().to(device), post, dataset, visible, evaluation, settings


@torch.inference_mode()
def score_author_endpoint(model, post, dataset, visible, evaluation, settings, device, plan, output):
    predictions, selections = dict(native={}, candidate={}), {}
    for rank in range(settings['world_size']):
        sampler = DistributedSampler(dataset, num_replicas=settings['world_size'], rank=rank, shuffle=False)
        loader = DataLoader(dataset, settings['batch_size'], sampler=sampler, collate_fn=collate_fn,
                            num_workers=settings['num_workers'], pin_memory=True, multiprocessing_context='spawn')
        for samples, targets in loader:
            sizes = torch.stack([target['orig_size'] for target in targets]).to(device)
            outputs = model(samples.to(device))
            canonical = post(outputs, sizes)
            for i, (target, native_row) in enumerate(zip(targets, canonical, strict=True)):
                image_id = int(target['image_id'])
                values = {key: outputs[key][i:i+1] for key in
                          ('pred_logits', 'pred_objectness', 'pred_novelty', 'pred_boxes', 'geometry_quality')}
                native, candidate, selection = select_native_representative_refill(post, values, sizes[i], visible, native_row)
                known = native['labels'] != 91
                if (image_id in selections or not torch.equal(native['labels'], candidate['labels'])
                        or any(not torch.equal(native[key][known], candidate[key][known]) for key in PREDICTION_FIELDS)):
                    raise ValueError('Repeated author image or changed native known detections or per-image unknown count')
                predictions['native'][image_id], predictions['candidate'][image_id] = native, candidate
                selections[image_id] = selection
            if len(selections) == settings['batch_size'] or len(selections) % 200 == 0:
                print(f'Evaluating author test {len(selections)}/{len(dataset)} images', flush=True)

    if set(selections) != set(dataset.ids):
        raise ValueError('Incomplete full author endpoint')
    native_metrics = evaluate_author_benchmark(predictions['native'], dataset.coco, visible, [], visible, evaluation)
    parity = native_metrics == plan['native_round7_metrics']
    write_json(output / 'native-parity.json', dict(passed=parity, actual=native_metrics,
                                                  expected=plan['native_round7_metrics']))
    if not parity:
        raise ValueError('Native author metrics disagree with the recorded S Task 1 round-seven metrics')
    result = compare(predictions, dataset, visible, evaluation, selections, plan['gate'])
    atomic_torch_save(predictions, output / 'predictions.pt')
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--author-endpoint', action='store_true')
    options = parser.parse_args()
    plan = checked(options.plan, options.plan_sha256)
    budget = 4952 if options.author_endpoint else 1024
    if (plan['protocol'], plan['task'], plan['formal'], plan['optimizer_updates'], plan['model_forwards']) != (
            's-owodb', 1, False, 0, budget):
        raise ValueError('Expected the registered fixed S Task 1 frozen ranking replay')
    selection_rule = plan.get('selection_rule', 'locked_geometry_rank')
    selector = {'locked_geometry_rank': select_locked_unknown,
                'native_representative_refill': select_native_representative_refill}[selection_rule]
    if Path(MSDA.__file__).resolve().parent != Path.cwd() or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']:
        raise ValueError('Use the pinned sm_86 extension at the repository root')
    device = torch.device('cpu' if options.preflight else 'cuda:0')
    if not options.preflight:
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind the admitted RTX 3090 by UUID')
    options.output.mkdir(parents=True, exist_ok=True)
    name = 'preflight.json' if options.preflight else 'comparison.json'
    with FileLock(str(options.output / 'run.lock'), timeout=0):
        if (options.output / name).exists():
            raise FileExistsError(options.output / name)
        if options.author_endpoint:
            if selection_rule != 'native_representative_refill' or plan['scope'] != 'frozen_author_round7':
                raise ValueError('Expected the qualified representative refill on the fixed round-seven reference')
            model, post, dataset, visible, evaluation, settings = prepare_author_endpoint(plan, device)
            result = dict(state='complete', plan_sha256=options.plan_sha256, formal=False, optimizer_updates=0,
                          protocol='s-owodb', task=1, checkpoint_epoch=plan['checkpoint_epoch'], images=len(dataset),
                          model_forwards=0 if options.preflight else len(dataset), selection_rule=selection_rule)
            if not options.preflight:
                result.update(score_author_endpoint(model, post, dataset, visible, evaluation, settings, device,
                                                    plan, options.output))
            write_json(options.output / name, result)
            return
        results = {}
        for fold, (dataset, entry, visible) in prepare_panels(plan).items():
            model, post, evaluation = prepare_model(plan, fold, visible, device)
            if options.preflight:
                results[fold] = dict(images=len(dataset), checkpoint=plan['folds'][fold]['checkpoint'],
                                     mixed_images=entry['mixed_images'])
            else:
                results[fold] = score_fold(fold, model, post, dataset, entry, visible, evaluation, device,
                                           plan, selector, options.output)
            del model
            print(f'Finished {fold}', flush=True)
        result = dict(state='complete', plan_sha256=options.plan_sha256, formal=False, optimizer_updates=0, folds=results,
                      model_forwards=0 if options.preflight else 1024, selection_rule=selection_rule)
        if not options.preflight:
            result['passed'] = all(row['passed'] for row in results.values())
        write_json(options.output / name, result)


if __name__ == '__main__':
    main()
