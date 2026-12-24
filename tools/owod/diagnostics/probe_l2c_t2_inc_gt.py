"""Read-only L2-Confirm T2 end-of-increment attribution, on the sealed known split only.

First seal each protocol with CUDA hidden. A separately authorized replay consumes
one immutable plan and observes each of the two native passes exactly once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

from datasets import build_dataset
from tools.owod.l2_confirm import confirm_files
from tools.owod.protocol import file_sha256, read_json
from util import box_ops, misc
from util.training_runtime import loader_worker_options

BASE = '55b167e860405970442398d8d33c99dbd12648d8'
EVALUATOR = '7c23491af524dd31cb052d2657e8e1fbddf17c2206e661514afb46e2098ea6e1'
SOURCE = Path(__file__).resolve().parents[3]
MODES = {'s-owodb': 'voc2007_11point', 'm-owodb': 'integral'}
ROLES = ('frozen', 'joint')


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def emit(path, data):
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False)
    with path.open('x', encoding='utf-8') as f:
        f.write(encoded + '\n')
    print(path, file_sha256(path), flush=True)


def digest(values):
    return hashlib.sha256(json.dumps(values, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def checked(path, expected):
    path = Path(path)
    require(file_sha256(path) == expected, f'Input changed: {path}')
    return path


def source_identity():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(SOURCE), *args], text=True).strip()
    require(git('rev-parse', 'HEAD^') == BASE or git('merge-base', BASE, 'HEAD') == BASE, 'base')
    require(git('diff', '--name-only', BASE) == str(Path(__file__).resolve().relative_to(SOURCE))
            and not git('status', '--porcelain', '--untracked-files=no'), 'unexpected source changes')
    checked(SOURCE / 'models/owod_benchmark_eval.py', EVALUATOR)
    return dict(commit=git('rev-parse', 'HEAD'), base=BASE, evaluator_sha256=EVALUATOR,
                entrypoint_sha256=file_sha256(Path(__file__)), torch=str(torch.__version__), numpy=np.__version__)


def load_arms(request):
    tag = request['protocol']
    require(tag in MODES and set(request['arms']) == set(ROLES), 'protocol or arms')
    saved, references, inputs = {}, {}, {}
    for role in ROLES:
        pin = request['arms'][role]
        checkpoint = Path(pin['checkpoint'])
        directory = checkpoint.parents[4]
        require(directory.name == pin['run_id'] and checkpoint == directory / tag / 'seed_42' /
                'stage_1/increment/checkpoint.pth', 'increment checkpoint path')
        launch = read_json(checked(directory / 'launch-plan.json', pin['launch_sha256']))
        require(launch['run_id'] == directory.name and launch['commit'] == BASE and
                launch['author_test_evaluations'] == 0 and launch['world_size'] == 1, 'launch identity')
        for path, expected in launch['inputs'].items():
            require(inputs.setdefault(path, expected) == expected, path)
        inputs[str(checkpoint)] = pin['checkpoint_sha256']
        config = read_json(checked(checkpoint.with_name('run_config.json'), pin['config_sha256']))
        # Only the original CPU-mapped metadata is read here. No model is built in seal mode.
        checked(checkpoint, pin['checkpoint_sha256'])
        torch.serialization.add_safe_globals([argparse.Namespace])
        ck = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
        args = ck['args']
        require(ck['epoch'] == 9 and len(ck['model']) > 0, 'epoch')
        for key, value in config.items():
            if key != 'owod_detector_profile':  # reporting metadata, generated separately
                require(json.loads(json.dumps(getattr(args, key, None), default=str)) == value, key)
        del ck
        require((args.owod_protocol, args.owod_stage, args.owod_phase, args.seed, args.batch_size,
                 args.num_queries, args.owod_max_detections, args.world_size, args.epochs,
                 args.author_test_evaluations, args.owod_discovery, args.full_10plus3) ==
                (tag, 1, 'increment', 42, 2, 100, 50, 1, 10, 0, True, True), 'locked config')
        require(Path(args.output_dir) == checkpoint.parent, 'output identity')
        ref_file = directory / 'archive/increment' / pin['replay'] / 'per-class.json'
        ref = read_json(checked(ref_file, pin['reference_sha256']))
        require(ref['run_id'] == directory.name and ref['checkpoint_sha256'] == pin['checkpoint_sha256']
                and ref['ap50_percent'] == pin['ap50_percent'] and ref['commit'] == BASE
                and ref['holdout_sha256'] == inputs[str(args.val_ann)] and ref['ap_mode'] == MODES[tag]
                and (ref['images'], ref['eval_batches'], ref['epoch']) == (1500, 750, 9), 'reference')
        saved[role], references[role] = args, ref
    for path, expected in inputs.items():
        if path not in [arm['checkpoint'] for arm in request['arms'].values()]:
            checked(path, expected)
    for key in ('owod_manifest', 'training_panels', 'l2_confirm_seal', 'val_ann', 'train_ann',
                'owod_image_root', 'owod_evaluation', 'owod_known_class_ids', 'owod_current_class_ids',
                'owod_previous_class_ids', 'lightweight', 'no_augmentation', 'no_random_crop',
                'instance_mode', 'num_workers', 'masks', 'cache_mode', 'discovery_scoring'):
        require(getattr(saved['joint'], key, None) == getattr(saved['frozen'], key, None), key)
    args = saved['frozen']
    doc, files = confirm_files(args, 1)
    require(doc['evaluation'] == args.owod_evaluation and doc['protocol'] == tag and
            doc['evaluation']['ap_mode'] == MODES[tag] and doc['evaluation']['iou_threshold'] == .5
            and files['known'] == Path(args.val_ann) and files['increment_train'] == Path(args.train_ann)
            and doc['l2_confirm_subset_sha256'] == args.l2_confirm_subset_sha256, 'panel or evaluation')
    prev, cur = doc['stages'][0]['classes'], doc['stages'][1]['classes']
    require(args.owod_previous_class_ids == prev and args.owod_current_class_ids == cur and
            args.owod_known_class_ids == prev + cur and len(set(prev + cur)) == 40 and
            all(set(map(int, ref['classes'])) == set(prev + cur) for ref in references.values()), 'class order')
    return saved, references, inputs


def loader(args):
    data = build_dataset('val', args)
    require(len(data) == 1500 and data.ids == sorted(data.coco.imgs), 'native loader order')
    return DataLoader(data, 2, sampler=SequentialSampler(data), drop_last=False,
                      collate_fn=misc.collate_fn, num_workers=args.num_workers, pin_memory=True,
                      **loader_worker_options(args.num_workers))


def target_record(t):
    return [t[k].tolist() for k in ('image_id', 'orig_size', 'size', 'source_objects', 'labels', 'boxes')]


def validate_one(coco, target, overflow):
    i = target['image_id'].item()
    image = coco.imgs[i]
    h, w = target['orig_size'].tolist()
    rh, rw = target['size'].tolist()
    gt = coco.imgToAnns[i]
    require([h, w] == [image['height'], image['width']] and target['labels'].tolist() ==
            [a['category_id'] for a in gt] and target['source_objects'].tolist() ==
            [int(str(a['owod_source_annotation_id']).split(':')[-1]) for a in gt], (i, 'identity'))
    # Recover the native float32 resize and normalize from the sealed source. The
    # dataset's original clipping is kept separate from the unclipped VOC GT.
    boxes = torch.tensor([a['bbox'] for a in gt], dtype=torch.float32).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    for a, (x, y, x2, y2) in zip(gt, boxes.tolist()):
        require([x+1, y+1, x2, y2] == a['voc_bbox'] and 0 <= x < w and 0 <= y < h
                and x < x2 <= w+1 and y < y2 <= h+1, (i, a['id'], 'audited source'))
        if x2 > w or y2 > h:
            # Exact author-conversion endpoints only, on a hash-pinned, raw-audited split.
            require((x2 <= w or x2 == w+1) and (y2 <= h or y2 == h+1), a['id'])
            overflow.append(a['id'])
    clipped = torch.minimum(boxes, boxes.new_tensor([w, h, w, h]))
    scaled = clipped * boxes.new_tensor([rw/w, rh/h, rw/w, rh/h])
    expected = box_ops.box_xyxy_to_cxcywh(scaled) / boxes.new_tensor([rw, rh, rw, rh])
    native = target['boxes']
    require(torch.equal(native, expected) and torch.isfinite(native).all() and
            (native[:, 2:] > 0).all(), (i, 'native transform'))
    xy = box_ops.box_cxcywh_to_xyxy(native)
    excess = torch.maximum(-xy[:, :2], xy[:, 2:] - 1).amax(1)
    require((excess <= torch.finfo(torch.float32).eps).all(), (i, 'normalized boundary', xy.tolist()))
    return [dict(image_id=i, annotation_id=gt[j]['id'], source=gt[j]['bbox'], voc=gt[j]['voc_bbox'],
                 native=native[j].tolist(), xyxy=xy[j].tolist(), excess=excess[j].item())
            for j in (excess > 0).nonzero().flatten().tolist()]


def seal(args, request, out, identity, inputs):
    data = loader(args)
    coco = data.dataset.coco
    records, overflow, rounding = [], [], []
    pixels = hashlib.sha256()
    for batch, (samples, targets) in enumerate(data, 1):
        require(len(targets) == 2 and torch.isfinite(samples.tensors).all(), batch)
        pixels.update(samples.tensors.numpy().tobytes())
        for target in targets:
            rounding.extend(validate_one(coco, target, overflow))
            records.append(target_record(target))
        if batch % 100 == 0:
            print(request['protocol'], 'CPU audit', batch, flush=True)
    ids = [row[0][0] for row in records]
    native = [coco.imgs[i]['owod_source_id'] for i in ids]
    evaluation = args.owod_evaluation['image_source_ids']
    require(ids == data.dataset.ids and len(records) == len(set(evaluation)) == len(evaluation) == 1500
            and set(native) == set(evaluation) and len(data) == 750, 'image order')
    require((len(coco.anns), len(overflow)) == ((8966, 930) if args.owod_protocol == 's-owodb'
                                             else (4056, 166)), 'raw source audit counts')
    require(digest(sorted(overflow)) == request['audited_plus_one_ids_sha256'], 'source boundary identities')
    receipt = dict(protocol=args.owod_protocol, images=len(records), batches=len(data), gt=len(coco.anns),
                   native_size_plus_one_ids=overflow, epsilon_cases=rounding,
                   pixels_sha256=pixels.hexdigest(), target_sha256=digest(records),
                   loader_order=native, evaluation_order=evaluation, numeric_image_ids=ids,
                   loader_order_sha256=digest(native), evaluation_order_sha256=digest(evaluation),
                   source_audit_sha256=request['source_audit_sha256'], model_forwards=0, gpus=0)
    emit(out / 'cpu.json', receipt)
    emit(out / 'plan.json', dict(request=request, identity=identity, inputs=inputs,
                                 cpu_sha256=file_sha256(out / 'cpu.json'),
                                 previous=args.owod_previous_class_ids, current=args.owod_current_class_ids,
                                 ap_mode=MODES[args.owod_protocol], queries=100, top_k=50, seed=42,
                                 batch_size=2, batches_per_arm=750, optimizer_updates=0, author_tests=0))


class Observe:
    def __init__(self):
        self.predictions = {}
        self.records = []
        self.candidates = {}

    def __call__(self, post, outputs, sizes, targets, results, *, samples):
        extra = post(outputs, sizes, include_top_indices=True)
        scores, labels, _ = post.candidate_scores(outputs)
        boxes = box_ops.box_cxcywh_to_xyxy(outputs['pred_boxes'])
        boxes = boxes * sizes[:, [1, 0, 1, 0]][:, None]
        require(scores.shape == (2, 100, 41) and labels.tolist() == list(post.known_ids) + [91]
                and torch.isfinite(scores).all() and torch.isfinite(boxes).all(), 'candidates')
        for j, (t, native, traced) in enumerate(zip(targets, results, extra)):
            i = t['image_id'].item()
            require(i not in self.predictions and len(native['labels']) == 50 and
                    all(torch.equal(x, traced[k]) for k, x in native.items()), (i, 'observer'))
            pos = traced['top_indices']
            require(torch.equal(native['labels'], labels[pos % 41]) and
                    torch.equal(native['boxes'], boxes[j, pos // 41]) and
                    torch.equal(native['scores'], scores[j].flatten()[pos]), (i, 'native refill'))
            self.records.append(target_record(t))
            self.predictions[i] = {k: v.cpu() for k, v in native.items()}
            self.candidates[i] = (boxes[j].cpu().numpy(), scores[j].cpu().numpy(), pos.tolist())


def reproduce(args, ckpt, reference, receipt, out, role):
    from engine import evaluate
    from models.graph_local.discovery import build
    from models.graph_local.routed_adapter import install_specs
    from models.owod_benchmark_eval import evaluate_author_benchmark

    torch.manual_seed(42)
    data = loader(args)
    coco = data.dataset.coco
    require(data.dataset.ids == receipt['numeric_image_ids'] and
            args.owod_evaluation['image_source_ids'] == receipt['evaluation_order'], 'order')
    ck = torch.load(ckpt, map_location='cpu', weights_only=True, mmap=True)
    model, criterion, post = build(args)
    install_specs(model, getattr(args, 'graph_adapter_specs', []))
    model.load_state_dict(ck['model'], strict=True)
    if 'pseudo_bank' in ck:
        criterion.bank.load_state_dict(ck['pseudo_bank'], strict=True)
    del ck
    device = torch.device('cuda:0')
    model.to(device).eval()
    criterion.to(device).eval()
    obs = Observe()
    known, old, new = args.owod_known_class_ids, args.owod_previous_class_ids, args.owod_current_class_ids
    # The original M frozen class reference used a direct pass, the others used engine.evaluate.
    engine_stats = None
    if 'engine_ap50_percent' in reference:
        engine_stats, _ = evaluate(model, criterion, post, data, coco, device, str(out),
                                   known, args.unknown_threshold, old, new,
                                   owod_specification=args.owod_evaluation, bbox_observer=obs)
    else:
        require(role == 'frozen' and args.owod_protocol == 'm-owodb', 'direct reference')
        with torch.no_grad():
            for step, (samples, targets) in enumerate(data, 1):
                sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
                outputs = model(samples.to(device))
                obs(post['bbox'], outputs, sizes, targets, post['bbox'](outputs, sizes), samples=samples)
                if step % 100 == 0:
                    print(role, step, flush=True)
    require(len(obs.records) == 1500 and digest(obs.records) == receipt['target_sha256'], 'native GT')
    stats = evaluate_author_benchmark(obs.predictions, coco, known, old, new, args.owod_evaluation,
                                      include_current_stats=True, include_previous_stats=True,
                                      include_matched_ids=True)
    measured = {k: 100 * stats[k + '_ap50'] for k in ('previous', 'current', 'known')}
    classes = {**stats['previous_class_stats'], **stats['current_class_stats']}
    errors = []
    for k, value in measured.items():
        if abs(value - reference['ap50_percent'][k]) > 1e-9:
            errors.append(k)
        if engine_stats is not None and value != 100 * engine_stats['owod_' + k + '_ap50']:
            errors.append('engine_' + k)
    for label, row in classes.items():
        ref = reference['classes'][str(label)]
        if (any(row[k] != ref[k] for k in ('gt', 'tp', 'fp')) or
                abs(row['ap50'] - ref['ap50']) > 1e-12 or
                row['tp'] != len(stats['matched_annotation_ids'][label])):
            errors.append(str(label))
    emit(out / (role + '.json'), dict(arm=role, images=len(obs.records), batches=len(data),
                                     ap50_percent=measured, classes=classes, errors=errors,
                                     matched_ids=stats['matched_annotation_ids']))
    require(not errors, ('reference mismatch, no attribution', errors))
    return obs, coco, stats


def trace_gt(annotation, observed, args, tp):
    from models.owod_benchmark_eval import overlaps, voc_prediction_box

    label, image = annotation['category_id'], annotation['image_id']
    boxes, scores, positions = observed.candidates[image]
    column = list(args.owod_known_class_ids).index(label)
    old = args.owod_previous_class_ids
    # Inclusive VOC coordinates. The float view keeps the same origin and unrounded endpoints.
    gt = np.asarray(annotation['voc_bbox'], dtype=float)
    floating = overlaps(gt, boxes.astype(float) + [1., 1., 0., 0.])
    native = overlaps(gt, [voc_prediction_box(b) for b in boxes])
    require(np.isfinite(floating).all() and np.isfinite(native).all(), annotation['id'])
    slots = {pos: j+1 for j, pos in enumerate(positions)}
    best = int(native.argmax())
    candidates = []
    for q in sorted(set(np.flatnonzero((native > .5) | (floating >= .5)).tolist()) | {best}):
        true = float(scores[q, column])
        strongest = int(scores[q, :len(old)].argmax())
        candidates.append(dict(query=q, box=boxes[q].tolist(), voc_iou=float(native[q]),
                               float_iou=float(floating[q]), true_score=true,
                               rank_in_query=1+int((scores[q] > true).sum()),
                               rank_in_image=1+int((scores > true).sum()),
                               tied_scores=int((scores == true).sum()), old_id=old[strongest],
                               old_score=float(scores[q, strongest]), unknown_score=float(scores[q, -1]),
                               true_slot=slots.get(q*41+column),
                               query_slots=[j+1 for j, pos in enumerate(positions) if pos//41 == q]))
    def fate(key):
        hits = [c for c in candidates if (c[key] > .5 if key == 'voc_iou' else c[key] >= .5)]
        if not hits:
            return 'no_box'
        if any(c['true_slot'] for c in hits):
            return 'admitted'
        if any(c['rank_in_query'] == 1 for c in hits):
            return 'top50_excluded_first'
        return 'top50_excluded_nonfirst'
    native_fate = fate('voc_iou')
    require(not tp or native_fate == 'admitted', ('true slot missing', annotation['id']))
    return dict(tp=tp, native=native_fate, floating=fate('float_iou'), candidates=candidates,
                best_query=best, max_float_iou=float(floating.max()), max_voc_iou=float(native.max()))


def pair(results, args, out):
    import gzip

    coco = results['frozen'][1]
    matched = {role: set().union(*map(set, stats['matched_annotation_ids'].values()))
               for role, (_, _, stats) in results.items()}
    counts = defaultdict(Counter)
    gains = defaultdict(Counter)
    with gzip.open(out / 'per-gt.jsonl.gz', 'xt', encoding='utf-8') as f:
        for i in results['frozen'][0].predictions:
            for a in coco.imgToAnns[i]:
                label, aid = a['category_id'], a['id']
                traces = {role: trace_gt(a, observation, args, aid in matched[role])
                          for role, (observation, _, _) in results.items()}
                frozen, joint = traces['frozen'], traces['joint']
                fate = ('difficult' if a['difficult'] else 'both' if frozen['tp'] and joint['tp'] else
                        'gain' if joint['tp'] else 'loss' if frozen['tp'] else 'neither')
                counts[label][fate] += 1
                if fate == 'gain':
                    gains[label][frozen['native']] += 1
                row = dict(annotation=a, source=coco.imgs[i]['owod_source_id'], category=coco.cats[label]['name'],
                           current=label in args.owod_current_class_ids, fate=fate, **traces)
                f.write(json.dumps(row, allow_nan=False) + '\n')
    summary = {}
    for group, ids in [('current', args.owod_current_class_ids), ('previous', args.owod_previous_class_ids)]:
        total = sum((counts[label] for label in ids), Counter())
        gained = sum((gains[label] for label in ids), Counter())
        require(sum(gained.values()) == total['gain'], 'exclusive gain denominator')
        summary[group] = dict(counts=total, net=total['gain']-total['loss'], frozen_on_gain=gained)
    if args.owod_protocol == 's-owodb':
        for role, (_, _, stats) in results.items():
            classes = {**stats['previous_class_stats'], **stats['current_class_stats']}
            summary[role + '_sensitivity'] = dict(
                bear=classes[23], toaster=classes[80],
                without_toaster_percent={key: 100*float(np.mean([classes[c]['ap50'] for c in ids if c != 80]))
                                         for key, ids in [('current', args.owod_current_class_ids),
                                                          ('known', args.owod_known_class_ids)]})
    emit(out / 'paired.json', dict(summary=summary, by_class=counts, gains=gains,
                                   per_gt_sha256=file_sha256(out / 'per-gt.jsonl.gz'),
                                   ranking='1 + strictly higher scores. Slot membership uses native indices.',
                                   matched='Native VOC one-to-one TP only. Nonfirst alone is not a miss.',
                                   candidates='All overlaps in either view, plus the best native query.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'replay'))
    parser.add_argument('input', type=Path, help='Pinned request for seal or sealed plan for replay')
    parser.add_argument('sha256')
    parser.add_argument('out', type=Path)
    cli = parser.parse_args()
    identity = source_identity()
    document = read_json(checked(cli.input, cli.sha256))
    if cli.mode == 'seal':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU seal must hide CUDA')
        request = document
    else:
        require(identity == document['identity'] and torch.cuda.device_count() == 1 and
                os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-') and
                torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 3090', 'replay device or source')
        request = document['request']
    args, refs, inputs = load_arms(request)
    cli.out.mkdir(exist_ok=False)
    if cli.mode == 'seal':
        seal(args['frozen'], request, cli.out, identity, inputs)
        return
    require(inputs == document['inputs'], 'changed pins')
    cpu = read_json(checked(cli.input.with_name('cpu.json'), document['cpu_sha256']))
    results = {}
    for role in ROLES:
        print('begin', role, flush=True)
        results[role] = reproduce(args[role], request['arms'][role]['checkpoint'], refs[role], cpu, cli.out, role)
    pair(results, args['frozen'], cli.out)


if __name__ == '__main__':
    main()
