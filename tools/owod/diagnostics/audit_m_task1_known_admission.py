"""Read-only M Task 1 known recall decomposition for three fixed round-ten detectors."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.graph_local.discovery import build_discovery_postprocessor
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.owod.diagnostics.audit_m_task1_assignment import cpu_result
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.run_m_task1_clean_parent import training_args
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run
from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


def trace(row, data, target, values, size, known, categories, scores, original, restricted, rows):
    image = int(target['image_id'])
    boxes = author_boxes(values['pred_boxes'][row], size)
    native = set(original['top_indices'].tolist())
    known_only = set(restricted['top_indices'].tolist())
    for ann in data.coco.imgToAnns.get(image, []):
        label = ann['category_id']
        if ann.get('difficult', 0):
            continue
        col = categories.index(label)
        iou = overlaps(np.asarray(ann['voc_bbox']), boxes)
        candidates = np.flatnonzero(iou > .5)
        record = dict(image=image, label=label, best_iou=float(iou.max()))
        if len(candidates):
            best = scores[candidates, col].max()
            indices = candidates * len(categories) + col
            record.update(native_overlap=bool(native.intersection(indices)),
                          known_overlap=bool(known_only.intersection(indices)),
                          joint_rank=1 + int((scores > best).sum()),
                          class_rank=1 + int((scores[:, :len(known)] > best).sum()))
        rows[ann['id']] = record


def classify(record, hit, restricted_hit):
    if hit:
        return 'hit'
    if record['best_iou'] <= .5:
        return 'geometry'
    if record['native_overlap']:
        return 'voc_conflict'
    if restricted_hit:
        return 'unknown_displacement' if record['joint_rank'] > 50 else 'cutoff_tie'
    if record['known_overlap']:
        return 'voc_conflict'
    return 'known_rank' if record['class_rank'] > 50 else 'cutoff_tie'


@torch.inference_mode()
def replay(arm, model, args, data, expected):
    known = args.owod_known_class_ids
    post = build_discovery_postprocessor(args)
    loader = DataLoader(data, batch_size=2, collate_fn=collate_fn)
    joint, restricted, rows = {}, {}, {}
    for step, (samples, targets) in enumerate(loader, 1):
        sizes = torch.stack([target['orig_size'] for target in targets]).cuda()
        values = model(samples.to('cuda'))
        original = post(values, sizes, include_top_indices=True)
        scores, cats, _ = post.candidate_scores(values)
        if cats.tolist() != list(known) + [91] or post.representative_refill:
            raise ValueError('Changed focal category layout or known-holdout path')
        # Keep every known score and box unchanged. Only remove Unknown from the diagnostic pool.
        top, indices = scores[..., :-1].flatten(1).topk(50, dim=1)
        q = indices // len(known)
        col = indices % len(known)
        for i, target in enumerate(targets):
            image = int(target['image_id'])
            h, w = sizes[i]
            boxes = box_cxcywh_to_xyxy(values['pred_boxes'][i, q[i]]) * torch.stack([w, h, w, h])
            alt = dict(scores=top[i], boxes=boxes, labels=cats[col[i]],
                       top_indices=q[i] * len(cats) + col[i])
            joint[image], restricted[image] = cpu_result(original[i]), cpu_result(alt)
            trace(i, data, target, values, sizes[i], known, cats.tolist(), scores[i].cpu().numpy(),
                  original[i], alt, rows)
        if step == 1 or step % 128 == 0 or step == len(loader):
            print(f'{arm}: Inference {step}/{len(loader)} batches', flush=True)

    def evaluate(predictions):
        result = evaluate_author_benchmark(predictions, data.coco, known, [], known,
                                            dict(args.owod_evaluation, diagnostic_current_precision=True),
                                            include_matched_ids=True, include_current_stats=True)
        matched = result.pop('matched_annotation_ids')
        result['current_class_stats'] = {str(k): v for k, v in result['current_class_stats'].items()}
        return result, {key for label in known for key in matched[label]}

    actual, hits = evaluate(joint)
    diagnostic, without = evaluate(restricted)
    if ((expected is not None and actual != expected)
            or len(rows) != sum(s['gt'] for s in actual['current_class_stats'].values())
            or not (hits | without) <= rows.keys()):
        raise ValueError(f'{arm} native held-out endpoint differs from archive')
    for key, record in rows.items():
        if ((key in hits and not record.get('native_overlap'))
                or (key in without and not record.get('known_overlap'))):
            raise ValueError('VOC match without qualifying query')
        record['outcome'] = classify(record, key in hits, key in without)
        record['restricted_hit'] = key in without
    return dict(actual=actual, without_unknown_diagnostic=diagnostic,
                counts=dict(Counter(v['outcome'] for v in rows.values())),
                regained=len(without - hits), lost=len(hits - without)), rows


def compare(before, after):
    if before.keys() != after.keys() or any((v['image'], v['label']) !=
                                           (after[k]['image'], after[k]['label']) for k, v in before.items()):
        raise ValueError('Different known target sets')
    return dict(Counter(v['outcome'] + '->' + after[k]['outcome'] for k, v in before.items()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    prior = read_json(verified(plan['prior_plan']))
    result = read_json(verified(plan['prior_comparison']))
    audit = read_json(verified(prior['audit_comparison']))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (commit != plan['commit'] or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or plan['extension_sha256'] != file_sha256(Path(MSDA.__file__))
            or prior['known_holdout'] != plan['known_holdout'] or prior['manifest'] != plan['manifest']
            or result['plan_sha256'] != plan['prior_plan']['sha256']
            or result['torch_version'] != str(torch.__version__) or prior['roadmap_id'] != 'G1-6-5'
            or (plan['roadmap_id'], plan['optimizer_updates'], plan['author_test_evaluations'])
            != ('G1-6-5a', 0, 0)):
        raise ValueError('Changed source or inputs')
    output = cli.output.resolve()
    with FileLock(str(output / 'audit.lock'), timeout=0):
        smoke()
        args = training_args(prior, 'control', output, 'cuda')
        configure_run(args)
        data = build_calibration_dataset(Path(args.owod_image_root), verified(plan['known_holdout']), args.lightweight)
        if (len(data), args.batch_size, args.owod_max_detections, args.owod_evaluation['known_only_screening'],
                args.owod_evaluation['iou_threshold']) != (1655, 2, 50, True, .5):
            raise ValueError('Expected the original M Task 1 holdout')
        report = dict(run_id=plan['run_id'], commit=commit, plan_sha256=cli.plan_sha256,
                      gpu_uuid=plan['gpu_uuid'], author_test_evaluations=0, optimizer_updates=0)
        write_json(output / 'preflight.json', report)
        rows = {}
        for arm in ('control', 'coverage', 'unknown_rank'):
            checkpoint = plan['checkpoints'][arm]
            if result[arm]['identity']['checkpoint_sha256'] != checkpoint['sha256']:
                raise ValueError('Unmatched model')
            model, _ = load_detector(args, verified(checkpoint), torch.device('cuda'))
            expected = (result['unknown_rank'] if arm == 'unknown_rank' else audit[arm])['known']
            report[arm], rows[arm] = replay(arm, model.eval(), args, data, expected)
            write_json(output / f'{arm}.json', rows[arm])
            print(arm, report[arm]['counts'], flush=True)
            del model
        report['paired'] = {arm: compare(rows[arm], rows['unknown_rank']) for arm in ('control', 'coverage')}
        write_json(output / 'comparison.json', report)


if __name__ == '__main__':
    main()
