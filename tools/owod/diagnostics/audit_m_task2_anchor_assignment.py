"""Measure shared encoder regression targets in the sealed M Task 2 fit cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
from scipy.optimize import linear_sum_assignment
import torch

from models.graph_local.instance_proposals import anchor_distance, nearby_anchor_ids
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.screening_data import write_json


@lru_cache(maxsize=32)
def native_grid(width, height):
    short, long = sorted((width, height))
    shortest = min(800, round(1333 * short / long))
    longest = int(shortest * long / short)
    h, w = (shortest, longest) if height <= width else (longest, shortest)
    grids = []
    for level, stride in enumerate((8, 16, 32, 64)):
        rows, columns = (h + stride - 1) // stride, (w + stride - 1) // stride
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing='ij')
        centers = (torch.stack((x, y), -1).reshape(-1, 2) + .5) / torch.tensor([columns, rows])
        grids.append(torch.cat((centers, torch.full_like(centers, .05 * 2 ** level)), -1))
    return torch.cat(grids)


def all_unique_assignment(truth, anchors, near):
    cells, columns = near.unique(return_inverse=True)
    distances = anchor_distance(truth[:, None], anchors[near])
    count = len(truth)
    # Each object has a fallback column. Prefer any real nearby cell to a fallback.
    missing = (count + 1) * (1 + float(distances.max()))
    cost = torch.full((count, len(cells) + count), missing)
    cost.scatter_(1, columns, distances)
    rows, assigned = linear_sum_assignment(cost.numpy())
    chosen_cost = cost[rows, assigned]
    return chosen_cost < missing, chosen_cost - distances[:, 0]


def audit(plan):
    inputs = plan['inputs']
    manifest = checked(**inputs['manifest'])
    receipt = checked(**inputs['materialization'])
    fit = checked(**inputs['increment_fit'])
    if (manifest['schema_version'], manifest['protocol'], receipt['state'], receipt['plan_sha256']) != (
            3, 'm-owodb', 'complete', plan['roster_plan_sha256']):
        raise ValueError('Changed M Task 2 source roles')
    role = receipt['cohorts']['increment-fit']
    image_count = plan['budget']['fit_images']
    if role['sha256'] != inputs['increment_fit']['sha256'] or role['images'] != image_count:
        raise ValueError('Changed fit budget')
    if len(fit['images']) != image_count or len(fit['annotations']) != role['annotations']:
        raise ValueError('Changed fit materialization')
    classes = set(manifest['stages'][1]['classes'])
    lookup = defaultdict(list)
    for annotation in fit['annotations']:
        if annotation['category_id'] not in classes:
            raise ValueError('Increment fit exposes an unreleased class')
        if not any(annotation.get(key) for key in ('difficult', 'iscrowd', 'ignore')):
            lookup[annotation['image_id']].append(annotation)
    ordered = sorted(fit['images'], key=lambda row: sha256(
        f'{plan["seed"]}:{row["owod_source_id"]}'.encode()).digest())
    panels = {}
    for name, images in (('fit-a', ordered[:image_count // 2]), ('fit-b', ordered[image_count // 2:])):
        counts, by_class = Counter(), Counter()
        for image in images:
            annotations = lookup[image['id']]
            if not annotations:
                continue
            w, h = image['width'], image['height']
            xywh = torch.tensor([a['bbox'] for a in annotations], dtype=torch.float32)
            scale = torch.tensor([w, h])
            lower = xywh[:, :2].clamp(min=0).minimum(scale)
            upper = (xywh[:, :2] + xywh[:, 2:]).clamp(min=0).minimum(scale)
            extent = upper - lower
            usable = (extent > 0).all(1)
            truth = torch.cat(((lower + upper) / 2, extent), -1)[usable] / scale.repeat(2)
            annotations = [annotation for annotation, keep in zip(annotations, usable.tolist()) if keep]
            if not annotations:
                continue
            anchors = native_grid(w, h)
            near = nearby_anchor_ids(truth, anchors, torch.arange(len(anchors)))
            _, shared_ids, sizes = near[:, 0].unique(return_inverse=True, return_counts=True)
            collision = sizes[shared_ids] > 1
            small = torch.tensor([annotation['area'] < 32**2 for annotation in annotations])
            counts.update(objects=len(annotations), small=int(small.sum()), shared=int(collision.sum()),
                          shared_small=int((small & collision).sum()))
            if collision.any():
                picked, penalty = all_unique_assignment(truth, anchors, near)
                rescued = small & collision & picked & (penalty <= plan['gate']['max_added_native_distance'])
                counts.update(shared_small_resolved=int(rescued.sum()))
                by_class.update(a['category_id'] for a, hit in zip(annotations, rescued.tolist()) if hit)
        gate = plan['gate']
        resolved = counts['shared_small_resolved']
        counts['shared_small_resolved'] = resolved
        panels[name] = dict(images=len(images), counts=dict(counts), resolved_by_class=dict(by_class),
                            passed=resolved >= gate['min_small_objects'] and
                            resolved >= gate['min_small_fraction'] * counts['small'] and
                            len(by_class) >= gate['min_classes'])
        print(name, dict(counts), flush=True)
    return panels


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 2, False):
        raise ValueError('Expected the preregistered M Task 2 fit-only allocation audit')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        path = args.output / 'comparison.json'
        if path.exists():
            raise FileExistsError(path)
        panels = audit(plan)
        write_json(path, dict(state='complete', plan_sha256=args.plan_sha256, formal=False,
                              model_forwards=0, optimizer_updates=0, panels=panels,
                              passed=all(row['passed'] for row in panels.values())))


if __name__ == '__main__':
    main()
