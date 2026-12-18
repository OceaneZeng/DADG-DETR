"""Attribute fixed formal detector outputs to geometry, class identity and Top-50 coverage."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.graph_local.discovery import build_discovery_postprocessor
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps, voc_prediction_box
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


def verified(entry):
    path = Path(entry['path'])
    if file_sha256(path) != entry['sha256']:
        raise ValueError(f'Input hash disagrees with the sealed plan: {path}')
    return path


def voc_boxes(boxes):
    return np.asarray([voc_prediction_box(box) for box in boxes.cpu().tolist()])


def target_coverage(annotation, all_boxes, strongest, selected_boxes, selected_labels, previous, current):
    label = annotation['category_id']
    role = 'previous' if label in previous else 'current' if label in current else 'unknown'
    label = 91 if role == 'unknown' else label
    truth = np.asarray(annotation['voc_bbox'])
    candidate = overlaps(truth, all_boxes) > 0.5
    admitted = overlaps(truth, selected_boxes) > 0.5
    correct = bool(np.any(admitted & (selected_labels == label)))
    available = bool(np.any(candidate))
    strongest_correct = role != 'unknown' and bool(np.any(candidate & (strongest == label)))
    if correct and not available:
        raise ValueError('Emitted geometry is missing from the same model forward')
    return role, Counter(objects=1, no_eligible_query=int(not available), typed_top50=int(correct),
                         eligible_without_typed_top50=int(available and not correct),
                         without_local_correct_known_argmax=int(available and not correct and role != 'unknown'
                                                                and not strongest_correct),
                         wrong_label_top50=int(bool(np.any(admitted & (selected_labels != label)))),
                         eligible_without_any_top50=int(available and not bool(np.any(admitted))))


@torch.inference_mode()
def observe(model, post, data, panel, previous, current):
    positions = {data.coco.imgs[image]['owod_source_id']: position for position, image in enumerate(data.ids)}
    indices = [positions[source] for source in panel]
    loader = DataLoader(Subset(data, indices), batch_size=1, collate_fn=collate_fn)
    groups = {role: Counter() for role in ('previous', 'current', 'unknown')}
    for step, (samples, targets) in enumerate(loader, 1):
        target = targets[0]
        image_id = int(target['image_id'])
        prediction = model(samples.to('cuda'))
        size = target['orig_size'].view(1, 2).to('cuda')
        h, w = size[0].tolist()
        all_boxes = voc_boxes(box_cxcywh_to_xyxy(prediction['pred_boxes'][0]) * size.new_tensor([w, h, w, h]))
        raw_known = prediction['pred_logits'][0][..., post.known_ids]
        strongest = raw_known.new_tensor(post.known_ids, dtype=torch.long)[raw_known.argmax(-1)].cpu().numpy()
        selected = post(prediction, size)[0]
        selected_boxes = voc_boxes(selected['boxes'])
        selected_labels = selected['labels'].cpu().numpy()
        for annotation in data.coco.imgToAnns[image_id]:
            if any(annotation.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
                continue
            role, counts = target_coverage(annotation, all_boxes, strongest, selected_boxes, selected_labels,
                                           previous, current)
            groups[role].update(counts)
        if step == 1 or step % 64 == 0:
            print(f'{step}/{len(panel)} images', flush=True)
    return {role: dict(counts) for role, counts in groups.items() if counts}


def run(plan, digest, key, output):
    if plan['scope'] != 'author_test_read_only_attribution' or plan['optimizer_updates'] != 0:
        raise ValueError('Expected the fixed read-only attribution plan')
    block = plan['protocols'][key]
    manifest_path = verified(block['manifest'])
    manifest, paths = stage_files(manifest_path, block['stage'])
    full = manifest['evaluation']['image_source_ids']
    panel_ids = [source for panel in block['panels'].values() for source in panel]
    if (manifest['protocol'] != key or paths['full_val'] != verified(block['annotation']).resolve()
            or len(panel_ids) != len(set(panel_ids)) or not set(panel_ids) <= set(full)
            or len(panel_ids) * len(block['checkpoints']) != block['model_forwards']):
        raise ValueError('Changed evaluation source, panels or forward budget')
    stage = manifest['stages'][block['stage']]
    current = set(stage['classes'])
    previous = set(stage['active_classes']) - current
    data = build_calibration_dataset(resolve_image_root(manifest_path, manifest), paths['full_val'])
    reports = {}
    for label, parent in block['checkpoints'].items():
        args = Namespace(**read_json(verified(parent['config'])))
        post = build_discovery_postprocessor(args)
        if list(post.known_ids) != stage['active_classes'] or post.max_detections != 50:
            raise ValueError('Changed native joint Top-50 class order')
        model, _ = load_detector(None, verified(parent['checkpoint']), torch.device('cuda'))
        model.eval()
        for panel_name, panel in block['panels'].items():
            print(f'{key}, {label}, {panel_name}', flush=True)
            reports.setdefault(label, {})[panel_name] = observe(model, post, data, panel, previous, current)
        del model
    write_json(output / 'comparison.json', dict(state='complete', formal=False, protocol=key, plan_sha256=digest,
               commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               model_forwards=block['model_forwards'], optimizer_updates=0, panels=reports))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--protocol', choices=('m-owodb', 's-owodb'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256'])).resolve()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (extension.parent != Path.cwd() or not visible.startswith('GPU-') or ',' in visible
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use the verified repository extension and one idle RTX 3090 bound by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if (args.output / 'comparison.json').exists():
            raise FileExistsError(args.output / 'comparison.json')
        run(plan, args.plan_sha256, args.protocol, args.output)


if __name__ == '__main__':
    main()
