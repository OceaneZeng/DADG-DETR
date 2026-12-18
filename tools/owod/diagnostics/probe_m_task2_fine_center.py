"""Measure dense center-resolution headroom on sealed M Task 2 training panels."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import read_json, resolve_image_root
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


DEVICE = torch.device('cuda:0')


def finest_variants(state):
    mask = state['masks'][0][0]
    h, w = mask.shape
    valid = ~mask.flatten()
    boxes = state['boxes'][0, :h * w][valid]
    valid_h, valid_w = (~mask[:, 0]).sum(), (~mask[0]).sum()
    steps = 0.25 / torch.stack((valid_w, valid_h)).clamp_min(1).to(boxes)
    signed_offsets = boxes.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * steps
    center = (boxes[:, None, :2] + signed_offsets).reshape(-1, 2)
    extent = (boxes[:, None, 2:] + 2 * signed_offsets).reshape(-1, 2)
    raw = boxes.repeat_interleave(4, dim=0)
    return dict(native=boxes, center=torch.cat((center, raw[:, 2:]), dim=1)[((center > 0) & (center < 1)).all(1)],
                size=torch.cat((raw[:, :2], extent), dim=1)[((extent > 0) & (extent < 1)).all(1)])


def covered(boxes, truth, shape):
    height, width = shape
    scale = boxes.new_tensor([width, height, width, height])
    corners = (box_cxcywh_to_xyxy(boxes) * scale).to(torch.float64)
    corners[:, :2] += 1
    corners = (corners * 10).round() / 10
    intersection = (torch.minimum(corners[:, None, 2:], truth[:, 2:])
                    - torch.maximum(corners[:, None, :2], truth[:, :2]) + 1).clamp_min(0).prod(-1)
    area = (corners[:, 2:] - corners[:, :2] + 1).prod(-1)[:, None]
    truth_area = (truth[:, 2:] - truth[:, :2] + 1).prod(-1)
    return ((intersection / (area + truth_area - intersection).clamp_min(1e-8)) > 0.5).any(0)


@torch.inference_mode()
def observe(model, dataset, previous, current):
    groups = {key: Counter() for key in ('previous', 'current')}
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    for index, (samples, targets) in enumerate(loader, 1):
        target = targets[0]
        annotated = dataset.coco.imgToAnns[int(target['image_id'])]
        small = [row for row in annotated if row['area'] < 32 ** 2 and not any(
            row.get(flag) for flag in ('iscrowd', 'difficult', 'ignore'))]
        prediction = model(samples.to(DEVICE))
        if small:
            labels = torch.tensor([row['category_id'] for row in small], device=DEVICE)
            truth = torch.tensor([row['voc_bbox'] for row in small], device=DEVICE, dtype=torch.float64)
            boxes = finest_variants(prediction['geometry'])
            coverage = {name: covered(rows, truth, target['orig_size'].tolist()) for name, rows in boxes.items()}
            for role, categories in (('previous', previous), ('current', current)):
                eligible = torch.isin(labels, categories)
                native = coverage['native'] & eligible
                gains = {name: int((hit & ~native & eligible).sum()) for name, hit in coverage.items() if name != 'native'}
                groups[role].update(objects=int(eligible.sum()), native=int(native.sum()),
                                    center_new=gains['center'], size_new=gains['size'])
        if index == 1 or index % 48 == 0:
            print(f'{index}/{len(dataset)} images', flush=True)
    return {name: dict(counter) for name, counter in groups.items()}


def run(plan, digest, output):
    source = plan['server_inputs']
    materialization = verified(source['materialization'])
    roster_path = materialization.parent.parent / 'inputs' / Path(plan['data_rosters']['path']).name
    roster = read_json(verified({'path': roster_path, 'sha256': plan['data_rosters']['sha256']}))
    manifest_path = verified(roster['inputs']['manifest'])
    manifest = read_json(manifest_path)
    if roster['protocol'] != 'm-owodb' or plan['task'] != 2 or plan['formal'] or manifest['schema_version'] != 3:
        raise ValueError('Expected the sealed M Task 2 feasibility plan')
    root = resolve_image_root(manifest_path.resolve(), manifest)
    receipts = read_json(materialization)
    if receipts['plan_sha256'] != plan['data_rosters']['sha256'] or receipts['state'] != 'complete':
        raise ValueError('The sealed image provenance audit is missing')
    model, _ = load_detector(None, verified(plan['checkpoint']), DEVICE)
    model.eval()
    classes = {key: torch.tensor(roster[key], device=DEVICE) for key in ('previous', 'current')}
    reports = {}
    for panel, group in source['panels'].items():
        print(panel, flush=True)
        data = build_calibration_dataset(root, verified(group))
        expected = roster['holdout'][panel]
        if (data.ids != expected['image_ids'] or len(data.ids) != group['images']
                or [data.coco.imgs[i]['owod_source_id'] for i in data.ids] != expected['source_ids']):
            raise ValueError(f'Changed panel identity: {panel}')
        hashes = receipts['cohorts'][panel]['image_sha256']
        for i, sha256 in zip(data.ids, hashes, strict=True):
            verified({'path': root / data.coco.imgs[i]['file_name'], 'sha256': sha256})
        rows = observe(model, data, **classes)
        counts = rows['current']
        reports[panel] = dict(coverage=rows, images=len(data), gate=(counts['objects'] > 0
            and counts['center_new'] >= 10 and counts['center_new'] - counts['size_new'] >= .05 * counts['objects']))
    if sum(row['images'] for row in reports.values()) != plan['budget']['model_forwards']:
        raise ValueError('Changed sealed forward budget')
    write_json(output / 'comparison.json', dict(state='complete', plan_sha256=digest, formal=False,
               commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               optimizer_updates=0, panels=reports, passed=all(row['gate'] for row in reports.values())))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    extension = verified(dict(path=MSDA.__file__, sha256=plan['server_inputs']['extension_sha256']))
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (extension.resolve().parent != Path.cwd() or not device.startswith('GPU-') or ',' in device
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use the verified repo extension and one idle RTX 3090 bound by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if (args.output / 'comparison.json').exists():
            raise FileExistsError(args.output / 'comparison.json')
        run(plan, args.plan_sha256, args.output)


if __name__ == '__main__':
    main()
