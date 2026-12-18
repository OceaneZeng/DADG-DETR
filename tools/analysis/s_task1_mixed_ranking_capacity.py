"""Inventory fresh S Task 1 held-out sources for a paired ranking comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from tools.analysis.s_task1_dense_capacity import SIZES, box_size, capacity_inputs
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import resolve_image_root
from tools.owod.screening_data import write_json


def released_support(release, eligible, classes):
    source_ids = {row['id']: row['owod_source_id'] for row in release['images']}
    present, ordinary = defaultdict(set), defaultdict(Counter)
    for row in release['annotations']:
        category = row['category_id']
        if category not in classes:
            raise ValueError('Found annotations outside the released S Task 1 classes')
        source = source_ids[row['image_id']]
        if source in eligible:
            present[source].add(category)
            if not any(row.get(flag) for flag in ('iscrowd', 'difficult', 'ignore')):
                ordinary[source][category, box_size(row)] += 1
    return present, ordinary


def reserve_roles(folds, visible_quota, proxy_quota, size_minimum, order, present, ordinary, allow_mixed_visible):
    visible_pools, proxy_pools = {}, {}
    for fold, class_mask in folds.items():
        visible, proxy = map(set, (class_mask['visible'], class_mask['masked_proxy']))
        visible_pools[fold] = {}
        proxy_pools[fold] = {}
        for source in order:
            counts = ordinary[source]
            proxy_counts = {key: count for key, count in counts.items() if key[0] in proxy}
            has_visible = any(category in visible for category, _ in counts)
            mixed_visible = bool(present[source] & proxy)
            mixed_proxy = bool(present[source] & visible)
            if has_visible and (not mixed_visible or (allow_mixed_visible and proxy_counts)):
                visible_pools[fold][source] = mixed_visible
            if proxy_counts and (not mixed_proxy or has_visible):
                proxy_pools[fold][source] = mixed_proxy, proxy_counts

    used, assignments = set(), {}
    for fold, pool in sorted(visible_pools.items(), key=lambda entry: (len(entry[1]), entry[0])):
        priority = sorted(pool, key=pool.__getitem__)
        chosen = [source for source in priority if source not in used][:visible_quota]
        used.update(chosen)
        assignments[fold] = dict(visible_sources=chosen, visible_pool=len(pool),
                                 pure_visible_pool=sum(not mixed for mixed in pool.values()),
                                 mixed_visible_selected=sum(pool[source] for source in chosen))

    for fold, pool in sorted(proxy_pools.items(), key=lambda entry: (len(entry[1]), entry[0])):
        priority = sorted(pool, key=lambda source: pool[source][0])
        chosen, counts, sizes = [], Counter(), Counter()
        for size in (*SIZES, None):
            for source in priority:
                if len(chosen) == proxy_quota or (size is not None and sizes[size] >= size_minimum):
                    break
                mixed, support = pool[source]
                if source in used or (size is not None and not any(key[1] == size for key in support)):
                    continue
                chosen.append(dict(source_id=source, mixed=mixed))
                used.add(source)
                counts.update(support)
                for (_, bin_name), count in support.items():
                    sizes[bin_name] += count
        assignments[fold].update(
            proxy_sources=chosen, pure_proxy_pool=sum(not mixed for mixed, _ in pool.values()),
            mixed_proxy_pool=sum(mixed for mixed, _ in pool.values()),
            mixed_selected=sum(item['mixed'] for item in chosen),
            proxy_size_support={size: sizes[size] for size in SIZES},
            proxy_class_size_support={f'{category}/{size}': count for (category, size), count in sorted(counts.items())},
        )
    return assignments, used


def provenance_inputs(plan):
    if (plan['protocol'], plan['task'], plan['formal'], plan['model_forwards'], plan['optimizer_updates']) != (
            's-owodb', 1, False, 0, 0):
        raise ValueError('Expected the registered CPU-only S Task 1 provenance audit')
    receipt = checked(**plan['pure_capacity_result'])
    inputs = checked(**plan['pure_capacity_inputs'])
    if (receipt['state'] != 'complete' or receipt['witness_passed']
            or receipt['inputs_sha256'] != plan['pure_capacity_inputs']['sha256']
            or receipt['plan_sha256'] != inputs['plan']['sha256']):
        raise ValueError('The prior pure-role inventory binding changed')
    pure_plan = checked(**inputs['plan'])
    manifest, release, roster, historical, exclusions, hashes = capacity_inputs(pure_plan, inputs)
    classes = set(manifest['stages'][0]['classes'])
    for spec in roster['folds'].values():
        visible, proxy = set(spec['visible']), set(spec['masked_proxy'])
        if visible & proxy or visible | proxy != classes:
            raise ValueError('The complementary S class masks changed')
    extra_history, extra_images = {}, {}
    for name, reference in plan['additional_historical_annotations'].items():
        images = {row['owod_source_id']: row for row in checked(**reference)['images']}
        extra_history[name] = dict(sources=len(images), newly_excluded=len(images.keys() - exclusions))
        exclusions.update(images)
        for source, row in images.items():
            previous = extra_images.setdefault(source, row)
            if previous['file_name'] != row['file_name']:
                raise ValueError(f'Changed file binding for historical source {source}')
    return pure_plan, manifest, release, roster, historical, exclusions, hashes, extra_history, extra_images


def inventory(plan):
    pure_plan, manifest, release, roster, historical, exclusions, hashes, extra_history, _ = provenance_inputs(plan)
    classes = set(manifest['stages'][0]['classes'])
    target = pure_plan['capacity_target']
    visible_quota, proxy_quota = target['visible_images_per_fold'], target['proxy_images_per_fold']
    size_minimum = target['minimum_proxy_annotations_per_size_per_fold']
    present, ordinary = released_support(release, historical - exclusions, classes)
    order = sorted(ordinary, key=lambda source: sha256(f"{plan['source_order_seed']}:{source}".encode()).digest())
    folds, selected = reserve_roles(roster['folds'], visible_quota, proxy_quota, size_minimum, order, present, ordinary,
                                    plan.get('allow_mixed_visible_roles', False))
    root = resolve_image_root(Path(pure_plan['inputs']['manifest']['path']).resolve(), manifest)
    selected_images = {row['owod_source_id']: row['file_name'] for row in release['images']
                       if row['owod_source_id'] in selected}
    missing = sorted(source for source, filename in selected_images.items() if not (root / filename).is_file())
    passed = not missing and not selected & exclusions and len(selected) == len(folds) * (visible_quota + proxy_quota)
    passed = passed and all(len(item['visible_sources']) == visible_quota and len(item['proxy_sources']) == proxy_quota
                            and min(item['proxy_size_support'].values()) >= size_minimum for item in folds.values())
    return dict(state='complete', formal=False, model_forwards=0, optimizer_updates=0, final_seal=False,
                source_witness_passed=passed, selected_sources=len(selected), folds=folds, missing=missing,
                archived_image_hashes=len(hashes), extra_history=extra_history)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = inventory(checked(args.plan, args.plan_sha256))
    write_json(args.output, dict(plan_sha256=args.plan_sha256, **result))


if __name__ == '__main__':
    main()
