"""Diagnose and repair the held-out Current AP50 drop after M Task 2 finetuning."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import DiscoveryPostProcess, known_unknown_log_ratio
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.run_m_task2_decoder_distill import EXTENSION_SHA, PAIRED_VALIDATION_SHA, pin
from tools.owod.run_m_task2_masked_distill import DECODER, FROZEN
from util.box_ops import box_cxcywh_to_xyxy, box_iou, box_xyxy_to_cxcywh


SOURCE = Path('output/dual-protocol-reactivation-20261201').resolve()
CONTROL_DIR = SOURCE / 'm-task2-g1-2b-masked-distill-20261207'
CONTROL_SHA = '3f3af33c58f9f374c1452a28d1db081eefe84d5a7b8002bbae792f8020980cad'
ATTRIBUTION_DIR = SOURCE / 'm-task2-g1-2c-attribution-20261207'
PREDICTION_FIELDS = ('scores', 'labels', 'boxes')
METRICS = ('previous_ap50', 'current_ap50', 'known_ap50')


def registered_inputs():
    control = checked(CONTROL_DIR / 'comparison.json', CONTROL_SHA)
    if (control['status'], control['protocol'], control['task'], control['formal'],
            control['author_test_evaluations'], control['validation_sha256']) != (
            'complete', 'm-owodb', 2, False, 0, PAIRED_VALIDATION_SHA):
        raise ValueError('Expected the completed masked M Task 2 diagnostic')
    plan_path = CONTROL_DIR / DECODER / 'plan.json'
    plan = checked(plan_path, control['arms'][DECODER]['sha256'])
    manifest = checked(**plan['data_manifest'])
    previous, all_current = (stage['classes'] for stage in manifest['stages'][:2])
    current = plan['training_class_mask']['visible_current']
    panel = CONTROL_DIR / 'validation.json'
    validation = checked(panel, PAIRED_VALIDATION_SHA)
    ids = [row['owod_source_id'] for row in validation['images']]
    if (len(ids) != 384 or len(set(ids)) != 384 or current != all_current[::2]
            or set(ids) & set(manifest['evaluation']['image_source_ids'])):
        raise ValueError('Expected the sealed train-source holdout and the original training class mask')
    root = resolve_image_root(Path(plan['data_manifest']['path']).resolve(), manifest)
    specification = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask',
                         duplicate_test_entries=0, image_source_ids=ids)
    return control, plan, root, panel, specification, previous, current


def known_only_predictions(post, outputs, boxes):
    # Keep the exact native focal known scores and remove the unknown column before Top-50.
    scores, categories, _ = post.candidate_scores(outputs)
    scores = scores[0, :, :-1]
    k = min(post.max_detections, scores.numel())
    values, positions = scores.flatten().topk(k)
    return dict(scores=values.cpu(), labels=categories[positions % scores.shape[1]].cpu(),
                boxes=boxes[positions // scores.shape[1]].cpu())


def collect_match_stats(criterion, outputs, boxes, size, annotations, previous, current, totals):
    known = previous + current
    rows = [a for a in annotations if a['category_id'] in known
            and not a.get('difficult', 0) and not a.get('iscrowd', 0)]
    if not rows:
        return
    labels = torch.tensor([a['category_id'] for a in rows], device=boxes.device)
    gt_boxes = boxes.new_tensor([a['bbox'] for a in rows])
    gt_boxes[:, 2:] += gt_boxes[:, :2]
    h, w = size.unbind()
    normalized = box_xyxy_to_cxcywh(gt_boxes / torch.stack((w, h, w, h)))
    (queries, indices), = criterion.matcher(outputs, [dict(boxes=normalized, labels=labels)])
    queries, indices = queries.to(boxes.device), indices.to(boxes.device)
    matched = labels[indices]
    iou = box_iou(boxes[queries], gt_boxes[indices])[0].diag()
    focal = outputs['pred_logits'][0, queries, matched].sigmoid()
    ratios = known_unknown_log_ratio(outputs['pred_logits'][0, queries],
                                    outputs['pred_novelty'][0, queries], matched, known, 'focal')
    for group, classes in (('previous', previous), ('current', current)):
        select = torch.isin(matched, labels.new_tensor(classes))
        positive = select & (iou >= .5)
        count = int(select.sum())
        if count:
            totals[group].update(
                gt=int(torch.isin(labels, labels.new_tensor(classes)).sum()),
                assigned=count, localized=int(positive.sum()),
                novelty_wins=int((positive & (ratios >= 0)).sum()),
                iou_sum=float(iou[select].sum()), class_score_sum=float(focal[select].sum()))


@torch.inference_mode()
def attribute(endpoint, loader, dataset, specification, previous, current):
    device = torch.device('cuda:0')
    model, criterion = load_detector(None, Path(endpoint['checkpoint']), device)
    model.eval()
    known = previous + current
    if model.known_ids != known:
        raise ValueError('Checkpoint class scope differs from the sealed diagnostic')
    post = DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal')
    predictions = {name: {} for name in ('native', 'known_only')}
    totals = {group: Counter() for group in ('previous', 'current')}
    for step, (samples, targets) in enumerate(loader, 1):
        target, = targets
        image = int(target['image_id'])
        size = target['orig_size'].to(device)
        outputs = model(samples.to(device))
        h, w = size.unbind()
        boxes = box_cxcywh_to_xyxy(outputs['pred_boxes'][0]) * torch.stack((w, h, w, h))
        native, = post(outputs, size.reshape(1, 2))
        predictions['native'][image] = {key: native[key].cpu() for key in PREDICTION_FIELDS}
        predictions['known_only'][image] = known_only_predictions(post, outputs, boxes)
        collect_match_stats(criterion, outputs, boxes, size, dataset.coco.imgToAnns[image],
                            previous, current, totals)
        if step == 1 or step % 64 == 0:
            print(f'Evaluating sealed panel {step}/{len(dataset)}', flush=True)
    views = {}
    for name, rows in predictions.items():
        metrics = evaluate_author_benchmark(rows, dataset.coco, known, previous, current, specification)
        slots = Counter(label for row in rows.values() for label in row['labels'].tolist())
        views[name] = dict(metrics=metrics if name == 'native' else {k: metrics[k] for k in METRICS},
                           current_slots=sum(slots[label] for label in current), unknown_slots=slots[91])
    matched = {group: dict(counts, iou_mean=counts['iou_sum'] / max(1, counts['assigned']),
                           true_class_score_mean=counts['class_score_sum'] / max(1, counts['assigned']),
                           localized_fraction=counts['localized'] / max(1, counts['gt']),
                           novelty_win_fraction=counts['novelty_wins'] / max(1, counts['localized']))
               for group, counts in totals.items()}
    return dict(endpoint=endpoint, views=views, matched_known=matched)


def attribution(output, identity, inputs, preflight):
    control, _, root, panel, specification, previous, current = inputs
    phases = ('increment', 'finetune')
    endpoints = {arm: {phase: control['rows'][arm][phase]['endpoint'] for phase in phases}
                 for arm in (FROZEN, DECODER)}
    for rows in endpoints.values():
        for endpoint in rows.values():
            if file_sha256(Path(endpoint['checkpoint'])) != endpoint['sha256']:
                raise ValueError('Archived attribution checkpoint digest changed')
    plan = dict(identity, checkpoints=endpoints, optimizer_updates=0, max_frozen_passes=1,
                model_forwards=4 * 384, match='training Hungarian matcher, IoU >= 0.5 for novelty win rate')
    if preflight:
        pin(output / 'preflight.json', plan)
        return
    if read_json(output / 'preflight.json') != plan:
        raise ValueError('Attribution inputs differ from the CPU preflight')
    marker = output / 'pass-started.json'
    if marker.exists():
        raise FileExistsError('The single attribution pass has already started')
    dataset, loader = make_loader(root, panel, batch=1, workers=2)
    pin(marker, plan)
    rows = {}
    for arm, checkpoints in endpoints.items():
        rows[arm] = {}
        for phase, endpoint in checkpoints.items():
            print(f'Running {arm}/{phase}', flush=True)
            result = attribute(endpoint, loader, dataset, specification, previous, current)
            result['archived_redundant_native_slots'] = control['rows'][arm][phase]['redundant_native_slots']
            pin(output / arm / phase / 'heldout.json', result)
            rows[arm][phase] = result
    inc, ft = (rows[DECODER][phase] for phase in phases)
    inc_native, ft_native = (row['views']['native']['metrics']['current_ap50'] for row in (inc, ft))
    inc_known, ft_known = (row['views']['known_only']['metrics']['current_ap50'] for row in (inc, ft))
    drift = ft_known - inc_known
    crowding = (ft_native - ft_known) - (inc_native - inc_known)
    diagnosis = dict(native_drop=ft_native - inc_native, known_only_change=drift,
                     change_in_unknown_competition=crowding,
                     current_matched_novelty_win_change=(
                         ft['matched_known']['current']['novelty_win_fraction']
                         - inc['matched_known']['current']['novelty_win_fraction']),
                     combined_arm=drift < 0 and crowding < 0)
    pin(output / 'comparison.json', dict(plan, status='complete', rows=rows, diagnosis=diagnosis))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('attribution',))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the pinned CUDA extension in the shared repository root')
    if not args.preflight and (torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'
            or not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-')):
        raise ValueError('Use one admitted RTX 3090 bound by UUID')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        if (output / 'comparison.json').exists():
            raise FileExistsError(output / 'comparison.json')
        commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]),
                                          'rev-parse', 'HEAD'], text=True).strip()
        identity = dict(commit=commit, protocol='m-owodb', task=2, formal=False,
                        control_sha256=CONTROL_SHA, validation_sha256=PAIRED_VALIDATION_SHA,
                        validation_images=384, author_test_evaluations=0)
        attribution(output, identity, registered_inputs(), args.preflight)


if __name__ == '__main__':
    main()
