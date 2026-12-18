"""Find Task 2 fit objects localized by a sampled neighbor but missed by the primary anchor."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader, Subset

from models.graph_local.instance_proposals import nearby_anchor_ids
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import read_json, resolve_image_root
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy
from util.misc import collate_fn


def prepare(plan):
    inputs = plan['inputs']
    manifest_path = verified(inputs['manifest']).resolve()
    manifest = read_json(manifest_path)
    receipt = read_json(verified(inputs['materialization']))
    if (manifest['schema_version'], manifest['protocol'], receipt['state'], receipt['plan_sha256']) != (
            3, 'm-owodb', 'complete', plan['roster_plan_sha256']):
        raise ValueError('Changed M Task 2 fit provenance')
    root = resolve_image_root(manifest_path, manifest)
    fit_path = verified(inputs['increment_fit'])
    fit = read_json(fit_path)
    current = set(manifest['stages'][1]['classes'])
    sealed = receipt['cohorts']['increment-fit']
    if (sealed['sha256'] != inputs['increment_fit']['sha256'] or len(fit['images']) != sealed['images']
            or {row['category_id'] for row in fit['annotations']} != current):
        raise ValueError('Changed M fit annotation identity or categories')
    images = fit['images']
    ids = {image['id'] for image in images}
    sources = {image['owod_source_id'] for image in images}
    if len(ids) != len(images) or len(sources) != len(images) or sources & set(manifest['evaluation']['image_source_ids']):
        raise ValueError('The fit roster has repeated or author-test identities')
    gate = plan['gate']
    selection = plan['selection']
    amount = selection['images_per_half']
    split = len(images) // 2
    if (len(images) % 2 or split < amount or selection['fit_halves'] != 2 or gate['required_halves'] != 2
            or amount * 2 != plan['budget']['model_forwards'] or plan['budget']['optimizer_updates']):
        raise ValueError('Changed agreement on the M data roles or forward budget')
    ordered = sorted(range(len(images)), key=lambda i: sha256(
        f'{selection["seed"]}:{images[i]["owod_source_id"]}'.encode()).digest())
    cohorts = {'fit-a': ordered[:amount], 'fit-b': ordered[split:split + amount]}
    dataset = build_calibration_dataset(root, fit_path, source_objects=True)
    positions = {image_id: position for position, image_id in enumerate(dataset.ids)}
    if set(positions) != ids:
        raise ValueError('Changed loader fit image identity')
    rosters = {}
    for name, group in cohorts.items():
        selected = [images[i] for i in group]
        for i, image in zip(group, selected, strict=True):
            verified(dict(path=root / image['file_name'], sha256=sealed['image_sha256'][i]))
        rosters[name] = dict(images=selected, positions=[positions[image['id']] for image in selected])
    return dataset, rosters


def hits_by_cell(boxes, truth, size):
    h, w = size.tolist()
    candidates = (box_cxcywh_to_xyxy(boxes) * boxes.new_tensor([w, h, w, h])).double()
    candidates[:, :2] += 1
    candidates = (candidates * 10).round() / 10
    inter = (torch.minimum(truth[:, None, 2:], candidates[:, 2:]) -
             torch.maximum(truth[:, None, :2], candidates[:, :2]) + 1).clamp_min(0).prod(-1)
    union = (truth[:, 2:] - truth[:, :2] + 1).prod(-1)[:, None] + (
        candidates[:, 2:] - candidates[:, :2] + 1).prod(-1) - inter
    return (inter / union.clamp_min(1e-8)) > .5


def ordinary_annotation_rows(dataset, target):
    image_id = int(target['image_id'])
    annotations = {int(str(row['owod_source_annotation_id']).rsplit(':', 1)[-1]): row
                   for row in dataset.coco.imgToAnns[image_id]}
    rows = [annotations[obj] for obj in target['source_objects'].tolist()]
    if [row['category_id'] for row in rows] != target['labels'].tolist():
        raise ValueError(f'Target order or class changed: {image_id}')
    return [(i, row) for i, row in enumerate(rows) if not any(
        row.get(flag) for flag in ('difficult', 'iscrowd', 'ignore'))]


@torch.inference_mode()
def observe(model, dataset, cohort, device, gate):
    totals, classes = Counter(), Counter()
    audit_rows = []
    loader = DataLoader(Subset(dataset, cohort['positions']), batch_size=1, collate_fn=collate_fn)
    proposals = model.detr.transformer.instance_proposals
    if proposals.rank_within_level or proposals.match_encoder_counts:
        raise ValueError('Expected the unmodified native global encoder shortlist')
    multiplier = proposals.shortlist_multiplier
    for step, (samples, targets) in enumerate(loader, 1):
        target = targets[0]
        ordinary = ordinary_annotation_rows(dataset, target)
        geometry = model(samples.to(device))['geometry']
        if ordinary:
            ids = torch.where(geometry['valid'][0])[0]
            all_near = nearby_anchor_ids(target['boxes'].to(device), geometry['anchors'][0], ids)
            _, inv, counts = all_near[:, 0].unique(return_inverse=True, return_counts=True)
            rows = torch.tensor([i for i, _ in ordinary], device=device)
            shared = counts[inv][rows] > 1
            near = torch.searchsorted(ids, all_near[rows])
            truth = torch.tensor([row['voc_bbox'] for _, row in ordinary], dtype=torch.float64, device=device)
            hits = hits_by_cell(geometry['boxes'][0, ids], truth, target['orig_size'])
            sampled_hits = hits.gather(1, near)
            primary, sampled, dense = sampled_hits[:, 0], sampled_hits.any(1), hits.any(1)
            quota = geometry['chosen'].shape[1]
            shortlist = geometry['logits'][0, ids].topk(min(len(ids), quota * multiplier)).indices
            chosen = geometry['chosen'][0, geometry['active'][0]]
            shortlisted = hits[:, shortlist].any(1)
            selected = hits[:, torch.searchsorted(ids, chosen)].any(1)
            small = torch.tensor([row['area'] < 32**2 for _, row in ordinary], device=device)
            eligible = small & ~shared
            alternate_only = eligible & ~primary & sampled
            totals.update(objects=len(ordinary), small=int(small.sum()), noncolliding_small=int(eligible.sum()),
                          primary=int(primary.sum()), sampled=int(sampled.sum()), dense=int(dense.sum()),
                          shortlisted=int(shortlisted.sum()), selected=int(selected.sum()),
                          alternate_only_small=int(alternate_only.sum()),
                          alternate_only_small_with_shortlist=int((alternate_only & shortlisted).sum()),
                          alternate_only_small_with_selection=int((alternate_only & selected).sum()))
            for (_, row), hit in zip(ordinary, alternate_only.tolist(), strict=True):
                if hit:
                    classes[row['category_id']] += 1
                    audit_rows.append(dict(image_id=row['image_id'], annotation_id=row['id'], category=row['category_id']))
        if step == 1 or step % 64 == 0:
            print(f'Inference {step}/{len(loader)} batches', flush=True)
    count = totals['alternate_only_small']
    passed = (count >= gate['min_alternate_only_small_objects']
              and count >= totals['noncolliding_small'] * gate['min_alternate_only_small_fraction']
              and len(classes) >= gate['min_classes'])
    return dict(images=len(cohort['positions']), totals=dict(totals), alternate_only_by_class=dict(classes),
                alternate_only_targets=audit_rows, passed=passed)


def main(*, source_commit=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 2, False):
        raise ValueError('Expected the registered M Task 2 fit-only inventory')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['inputs']['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified CUDA extension from the repository root')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not args.preflight and (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
                               or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use one verified idle RTX 3090 bound by UUID')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        terminal = args.output / ('preflight.json' if args.preflight else 'comparison.json')
        if terminal.exists():
            raise FileExistsError(terminal)
        dataset, rosters = prepare(plan)
        checkpoint = verified(plan['inputs']['checkpoint'])
        commit = source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        summary = dict(state='complete', formal=False, plan_sha256=args.plan_sha256, commit=commit,
                       optimizer_updates=0, model_forwards=0,
                       source_ids={key: [row['owod_source_id'] for row in value['images']]
                                   for key, value in rosters.items()})
        if args.preflight:
            summary['loader_sample_objects'] = {
                name: len(ordinary_annotation_rows(dataset, dataset[cohort['positions'][0]][1]))
                for name, cohort in rosters.items()
            }
        else:
            device = torch.device('cuda:0')
            model, _ = load_detector(None, checkpoint, device)
            model.eval()
            panels = {}
            for name, cohort in rosters.items():
                print(f'Inspecting {name}', flush=True)
                panels[name] = observe(model, dataset, cohort, device, plan['gate'])
            summary.update(panels=panels, passed=all(row['passed'] for row in panels.values()),
                           model_forwards=sum(row['images'] for row in panels.values()))
        write_json(terminal, summary)


if __name__ == '__main__':
    main()
