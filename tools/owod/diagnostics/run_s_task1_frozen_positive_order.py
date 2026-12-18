"""Compare two final-classifier objectives on frozen S Task 1 detector queries."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.gnn_calibration import atomic_torch_save, build_calibration_dataset
from tools.owod.diagnostics.probe_s_task2_frozen_query_readout import capture_classifier
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


ARMS = ('focal', 'rank')
DEVICE = torch.device('cuda:0')
RANK_WEIGHT = 0.25
METRICS = ('known_ap50', 'current_ap50', 'u_recall', 'unknown_precision', 'unknown_predictions', 'a_ose', 'wi')


def verified(path, digest):
    path = Path(path)
    if file_sha256(path) != digest:
        raise ValueError(f'Input hash does not match the sealed record: {path}')
    return path


def running_status(output, state, **details):
    print(state, details, flush=True)
    write_json(output / 'status.json', dict(state=state, pid=os.getpid(), **details))


def get_model(fold, backbone, root):
    args = read_json(verified(fold['remote_args'], fold['args']['sha256']))
    args.update(backbone_weights=str(backbone), coco_path=str(root), device=str(DEVICE))
    model, criterion, posts = build(Namespace(**args))
    post = posts['bbox']
    if (model.known_ids != fold['visible'] or criterion.base.active_class_ids != fold['visible']
            or post.known_ids != fold['visible'] or post.scoring != 'focal' or post.max_detections != 50):
        raise ValueError('The parent does not have the sealed native scoring and visible classes')
    checkpoint = verified(fold['remote_parent'], fold['parent']['sha256'])
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if not saved['diagnostic_only'] or saved['rounds_done'] != 8 or int(saved['ema']['ema_update_count']) != 6144:
        raise ValueError('Expected the sealed diagnostic Round-8 parent')
    model.load_state_dict(saved['model'], strict=True)
    return model.to(DEVICE).eval().requires_grad_(False), criterion.to(DEVICE).eval(), post


def get_data(root, cohort):
    annotation = verified(cohort['remote_dataset'], cohort['dataset']['sha256'])
    data = build_calibration_dataset(root, annotation, lightweight=True, source_objects=True)
    if data.ids != cohort['image_ids']:
        raise ValueError(f'Changed image IDs in {annotation}')
    for image_id, source, digest in zip(data.ids, cohort['source_ids'], cohort['image_sha256'], strict=True):
        image = data.coco.imgs[image_id]
        if image['owod_source_id'] != source:
            raise ValueError(f'Changed image identity in {annotation}: {image_id}')
        verified(root / image['file_name'], digest)
    return data


def is_ordinary(ann):
    return not any(ann.get(flag) for flag in ('iscrowd', 'difficult', 'ignore'))


def ranking_pairs(output, target, annotations, known):
    if not annotations:
        return torch.empty((0, 3), dtype=torch.long, device=DEVICE)
    h, w = target['orig_size'].tolist()
    boxes = box_cxcywh_to_xyxy(output['pred_boxes'][0]) * output['pred_boxes'].new_tensor([w, h, w, h])
    truth = [ann['voc_bbox'] for ann in annotations]
    ious = np.stack([overlaps(np.asarray(voc_prediction_box(box)), truth) for box in boxes.cpu().tolist()])
    qualified = ious > 0.5
    partial = (ious >= 0.1) & ~qualified.any(axis=1, keepdims=True)
    composite = log_scores(output['pred_logits'][0][..., known], output['pred_objectness'][0]).cpu().numpy()
    labels = {label: column for column, label in enumerate(known)}
    pairs = []
    for index, ann in enumerate(annotations):
        positives = np.flatnonzero(qualified[:, index])
        alternatives = np.flatnonzero(partial[:, index])
        if positives.size and alternatives.size:
            column = labels[ann['category_id']]
            positive = positives[composite[positives, column].argmax()]
            alternative = alternatives[composite[alternatives, column].argmax()]
            pairs.append((int(positive), int(alternative), column))
    return torch.as_tensor(pairs, device=DEVICE, dtype=torch.long).reshape(-1, 3)


def log_scores(logits, objectness):
    return F.logsigmoid(logits) + F.logsigmoid(objectness).unsqueeze(-1)


def score_gaps(logits, objectness, pairs):
    positive, partial, column = pairs.unbind(-1)
    scores = log_scores(logits[0], objectness[0])
    return scores[partial, column] - scores[positive, column]


def initialize_head(model, columns):
    detector = model.detr
    original = detector.class_embed[detector.transformer.decoder.num_layers - 1]
    if not isinstance(original, nn.Linear) or original.bias is None:
        raise ValueError('Expected the native linear final classifier')
    head = nn.Linear(original.in_features, len(columns), device=DEVICE, dtype=original.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(original.weight.index_select(0, columns))
        head.bias.copy_(original.bias.index_select(0, columns))
    return head


@torch.no_grad()
def collect_fit(model, criterion, head, data, known, output, tag):
    cache = []
    inversion_classes = set()
    inversion_images = 0
    eligible_pairs = 0
    loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
    with capture_classifier(model) as features:
        for step, (samples, targets) in enumerate(loader, 1):
            target = targets[0]
            image = int(target['image_id'])
            annotations = [ann for ann in data.coco.imgToAnns[image] if is_ordinary(ann)]
            ordinary_source_objects = {int(str(ann['owod_source_annotation_id']).rsplit(':', 1)[-1])
                                       for ann in annotations}
            keep = torch.as_tensor([int(i) in ordinary_source_objects for i in target['source_objects']], dtype=torch.bool)
            truth = {key: target[key][keep].to(DEVICE) for key in ('labels', 'boxes')}
            if not len(truth['labels']) or not set(truth['labels'].tolist()) <= set(known):
                raise ValueError(f'Fit image has no supervised visible-class target: {image}')
            prediction = model(samples.to(DEVICE))
            target_features = features(prediction).detach()
            if step == 1:
                torch.testing.assert_close(head(target_features), prediction['pred_logits'][..., known],
                                           rtol=1e-5, atol=1e-6)
            assignment = criterion.matcher(prediction, [truth])
            pairs = ranking_pairs(prediction, target, annotations, known)
            gaps = score_gaps(prediction['pred_logits'][..., known], prediction['pred_objectness'], pairs)
            inverted = gaps > 0
            inversion_images += int(bool(inverted.any()))
            inversion_classes.update(known[column] for column in pairs[inverted, 2].tolist())
            eligible_pairs += len(pairs)
            logits, boxes, objectness = (prediction[key].detach() for key in ('pred_logits', 'pred_boxes', 'pred_objectness'))
            cache.append((target_features, logits, boxes, objectness, truth, assignment, pairs))
            if step == 1 or step % 64 == 0:
                running_status(output, 'collecting_fit_features', fold=tag, images=step)
    return cache, dict(images=len(cache), parent_inversion_images=inversion_images,
                       parent_inversion_classes=sorted(inversion_classes), eligible_pairs=eligible_pairs)


def fit_readouts(heads, columns, criterion, cache, plan):
    settings = plan['comparison']
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
                  for arm, head in heads.items()}
    updates = dict.fromkeys(ARMS, 0)
    for features, parent_logits, boxes, objectness, truth, assignment, pairs in cache:
        for arm, head in heads.items():
            known_logits = head(features)
            logits = parent_logits.index_copy(-1, columns, known_logits)
            loss = criterion.base.loss_labels(dict(pred_logits=logits, pred_boxes=boxes),
                                               [truth], assignment, len(truth['labels']), log=False)['loss_ce']
            if arm == 'rank' and len(pairs):
                loss = loss + RANK_WEIGHT * F.softplus(score_gaps(known_logits, objectness, pairs)).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Non-finite {arm} classifier loss')
            optimizers[arm].zero_grad(set_to_none=True)
            loss.backward()
            if not all(bool(torch.isfinite(param.grad).all()) for param in head.parameters()):
                raise ValueError(f'Non-finite {arm} classifier gradient')
            optimizers[arm].step()
            updates[arm] += 1
    return updates


@torch.inference_mode()
def evaluate(model, post, heads, columns, data, fold, output, tag):
    known = fold['visible']
    predictions = {arm: {} for arm in ('parent', *ARMS)}
    inversion_counts = dict.fromkeys(predictions, 0)
    pair_count = 0
    loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
    with capture_classifier(model) as features:
        for step, (samples, targets) in enumerate(loader, 1):
            target = targets[0]
            image = int(target['image_id'])
            size = target['orig_size'].view(1, 2).to(DEVICE)
            annotations = [ann for ann in data.coco.imgToAnns[image] if ann['category_id'] in known and is_ordinary(ann)]
            parent = model(samples.to(DEVICE))
            frozen_features = features(parent)
            pairs = ranking_pairs(parent, target, annotations, known)
            pair_count += len(pairs)
            for arm in predictions:
                logits = parent['pred_logits'] if arm == 'parent' else parent['pred_logits'].index_copy(
                    -1, columns, heads[arm](frozen_features))
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError(f'Non-finite {arm} logits on holdout image {image}')
                inversion_counts[arm] += int((score_gaps(logits[..., known], parent['pred_objectness'], pairs) > 0).sum())
                # Each arm uses the same parent boxes and discovery scores from this single forward.
                result = post(dict(parent, pred_logits=logits), size)[0]
                predictions[arm][image] = {key: result[key].cpu() for key in ('scores', 'boxes', 'labels')}
            if step == 1 or step % 64 == 0:
                running_status(output, 'evaluating_holdout', fold=tag, images=step)
    metrics = {arm: evaluate_author_benchmark(rows, data.coco, known, [], known, fold['evaluation'])
               for arm, rows in predictions.items()}
    return ({arm: {name: selected[name] for name in METRICS} for arm, selected in metrics.items()},
            inversion_counts, pair_count, predictions)


def gates(metrics, inversions, thresholds):
    reference, candidate = metrics['focal'], metrics['rank']
    delta = {key: candidate[key] - reference[key] for key in METRICS}
    return dict(known_ap50=candidate['known_ap50'] >= thresholds['known_ap50_min'],
                known_improvement=delta['known_ap50'] >= thresholds['known_ap50_delta_vs_control_min'],
                u_recall=delta['u_recall'] >= thresholds['u_recall_delta_vs_control_min'],
                unknown_precision=delta['unknown_precision'] >= thresholds['unknown_precision_delta_vs_control_min'],
                wi=delta['wi'] <= thresholds['wi_delta_vs_control_max'],
                aose=delta['a_ose'] <= max(1, 0.05 * reference['a_ose']),
                inversion_reduction=inversions['rank'] < inversions['focal'], frozen_geometry=True)


def run(plan, plan_digest, root, backbone, output, commit):
    staged = {}
    fit_settings = plan['comparison']['fit_signal_minimum_each_fold']
    for tag, fold in plan['folds'].items():
        columns = torch.as_tensor(fold['visible'], device=DEVICE)
        model, criterion, post = get_model(fold, backbone, root)
        fit_data = get_data(root, fold['fit'])
        holdout_data = get_data(root, fold['holdout'])
        heads = {arm: initialize_head(model, columns) for arm in ARMS}
        cache, summary = collect_fit(model, criterion, heads['focal'], fit_data, fold['visible'], output, tag)
        if (summary['parent_inversion_images'] < fit_settings['parent_inversion_images']
                or len(summary['parent_inversion_classes']) < fit_settings['parent_inversion_classes']):
            report = dict(state='stopped_missing_fit_signal', plan_sha256=plan_digest, commit=commit, fold=tag,
                          optimizer_updates=0, fit=summary,
                          image_forwards=sum(len(row[5]) for row in staged.values()) + len(cache))
            write_json(output / 'comparison.json', report)
            running_status(output, report['state'], fold=tag, fit=summary)
            return
        staged[tag] = model.cpu(), criterion, post, heads, columns, cache, summary, holdout_data

    results = {}
    for tag, fold in plan['folds'].items():
        model, criterion, post, heads, columns, cache, summary, data = staged.pop(tag)
        running_status(output, 'fitting_classifiers', fold=tag)
        updates = fit_readouts(heads, columns, criterion, cache, plan)
        metrics, inversions, pairs, predictions = evaluate(model.to(DEVICE), post, heads, columns, data, fold, output, tag)
        gate = gates(metrics, inversions, plan['gate_all_per_fold'])
        results[tag] = dict(fit=summary, updates=updates, image_forwards=len(cache) + len(data),
                            metrics=metrics, holdout_inversions=inversions,
                            holdout_pairs=pairs, gates=gate, passed=all(gate.values()))
        atomic_torch_save(dict(plan_sha256=plan_digest, heads={arm: head.state_dict() for arm, head in heads.items()},
                               predictions=predictions), output / f'{tag}-artifacts.pt')
        model.cpu()
        write_json(output / f'{tag}.json', results[tag])
    image_forwards = sum(row['image_forwards'] for row in results.values())
    optimizer_updates = sum(sum(row['updates'].values()) for row in results.values())
    write_json(output / 'comparison.json', dict(state='complete', formal=False, commit=commit,
               plan_sha256=plan_digest, folds=results, image_forwards=image_forwards,
               optimizer_updates=optimizer_updates, passed=all(row['passed'] for row in results.values())))
    running_status(output, 'complete', passed=all(row['passed'] for row in results.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--extension-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(verified(args.plan, args.plan_sha256))
    if plan['formal'] or plan['protocol'] != 's-owodb' or plan['task'] != 1 or len(plan['folds']) != 2:
        raise ValueError('Expected the locked two-fold S-OWODB Task 1 diagnostic')
    counts = [(len(fold['fit']['image_ids']), len(fold['holdout']['image_ids'])) for fold in plan['folds'].values()]
    if counts != [(192, 256)] * 2:
        raise ValueError('Expected the sealed 192-image fit and 256-image holdout per fold')
    bound = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not bound.startswith('GPU-') or ',' in bound or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified idle RTX 3090 by UUID')
    extension = verified(MSDA.__file__, args.extension_sha256)
    if extension.resolve().parent != Path.cwd():
        raise ValueError('The extension must be loaded from the repository root')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    inputs = plan['inputs']
    manifest_path = verified(inputs['manifest']['path'], inputs['manifest']['sha256'])
    manifest = read_json(manifest_path)
    verified(inputs['release']['path'], inputs['release']['sha256'])
    backbone = verified(inputs['server_backbone']['path'], inputs['server_backbone']['sha256'])
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if (args.output / 'comparison.json').exists():
            raise FileExistsError(f'There is already an endpoint in {args.output}')
        run(plan, args.plan_sha256, resolve_image_root(manifest_path, manifest), backbone, args.output, commit)


if __name__ == '__main__':
    main()
