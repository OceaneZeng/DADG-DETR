"""Inventory independent official training-source panels for the frozen S Task 1 folds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


SIZES = ('small', 'medium', 'large')
ROLES = ('visible_holdout', 'proxy_holdout')


def archived_identities(value, sources, hashes):
    if isinstance(value, list):
        for row in value:
            archived_identities(row, sources, hashes)
    elif isinstance(value, dict):
        for key, row in value.items():
            if key in {'source_ids', 'fit_sources', 'eval_sources', 'image_source_ids'} and isinstance(row, list):
                sources.update(str(source).zfill(12) for source in row)
            elif key in {'image_sha256', 'images_sha256'} and isinstance(row, list):
                hashes.update(row)
            else:
                archived_identities(row, sources, hashes)


def witness(pools, quotas, support, images, root, known_hashes, size_minimum):
    used, digests = set(), set(known_hashes)
    assignments = {}
    for role in sorted(pools, key=lambda key: ('proxy_holdout' not in key, len(pools[key]), key)):
        chosen, counts = [], Counter()
        order = sorted(pools[role])
        strata = SIZES if role.endswith('/proxy_holdout') else ()
        for size in (*strata, None):
            for source in order:
                if (size is not None and counts[size] >= size_minimum) or len(chosen) == quotas[role]:
                    break
                if source in used or (size is not None and support[source][size] == 0):
                    continue
                digest = file_sha256(root / images[source]['file_name'])
                if digest not in digests:
                    chosen.append(dict(source_id=source, image_sha256=digest))
                    counts.update(support[source])
                    used.add(source)
                    digests.add(digest)
        assignments[role] = dict(images=chosen, size_support={size: counts[size] for size in SIZES},
                                 source_and_known_content_feasible=len(chosen) == quotas[role]
                                 and all(counts[size] >= size_minimum for size in strata))
    return assignments


def inventory(plan, inputs):
    bound = plan['inputs']
    for key, original_key in (('old_eligibility', 'prior_author_train_eligibility'),
                              ('current_roster', 'completed_roster'), ('current_materialization', 'materialization'),
                              ('raw_result', 'raw_result'), ('size_result', 'size_result')):
        if inputs[key]['sha256'] != bound[original_key]['sha256']:
            raise ValueError(f'Changed registered input binding: {key}')
    manifest = checked(**bound['manifest'])
    stage = manifest['stages'][0]
    if (manifest['schema_version'], manifest['protocol'], stage['sha256']['increment_train']) != (
            3, 's-owodb', bound['release']['sha256']):
        raise ValueError('Expected the pinned schema-3 S Task 1 release')
    release = checked(**bound['release'])
    images = {row['owod_source_id']: row for row in release['images']}
    by_id = {row['id']: row['owod_source_id'] for row in release['images']}
    if len(images) != len(by_id) or len(images) != len(release['images']) or images.keys() != set(manifest['splits']['t1_train']):
        raise ValueError('Released image identities differ from the author Task 1 training list')
    root = resolve_image_root(Path(bound['manifest']['path']).resolve(), manifest)
    historical = checked(**inputs['old_eligibility'])
    base_eligible = set().union(*map(set, historical.values()))
    if not base_eligible <= images.keys():
        raise ValueError('Historical eligibility contains source IDs outside the author release')
    roster = checked(**inputs['current_roster'])
    materialized = checked(**inputs['current_materialization'])
    raw, size = checked(**inputs['raw_result']), checked(**inputs['size_result'])
    if (materialized['plan_sha256'] != inputs['current_roster']['sha256'] or not raw['state'] == size['state'] == 'complete'
            or raw['qualifying_directions'] or size['size_effect']['outcome'] != 'residual_fold_difference'):
        raise ValueError('Changed native cohort receipt or diagnostic decision')
    exclusions = set(manifest['evaluation']['image_source_ids'])
    hashes = set()
    for record in (roster, materialized, *(checked(**entry) for entry in inputs['documented_history'].values())):
        archived_identities(record, exclusions, hashes)
    eligible = base_eligible - exclusions
    classes = set(stage['classes'])
    present, support = defaultdict(set), defaultdict(Counter)
    for annotation in release['annotations']:
        source = by_id[annotation['image_id']]
        category = annotation['category_id']
        if category not in classes:
            raise ValueError('Found a category outside the released Task 1 labels')
        if source not in eligible:
            continue
        present[source].add(category)
        if not any(annotation.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
            width, height = annotation['bbox'][2:]
            area = width * height
            key = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
            support[source][key] += 1
    pools, quotas, missing = {}, {}, {}
    target = plan['capacity_target']
    for fold, spec in roster['folds'].items():
        visible, proxy = map(set, (spec['visible'], spec['masked_proxy']))
        if visible & proxy or visible | proxy != classes:
            raise ValueError(f'Changed released class roles in {fold}')
        for role, labels, count in zip(ROLES, (visible, proxy),
                                       (target['visible_images_per_fold'], target['proxy_images_per_fold']), strict=True):
            key = f'{fold}/{role}'
            pure = {source for source in support if present[source] <= labels}
            pools[key] = {source for source in pure if (root / images[source]['file_name']).is_file()}
            missing[key] = len(pure - pools[key])
            quotas[key] = count
    shared_capacity = []
    for count in range(1, len(pools) + 1):
        for roles in combinations(pools, count):
            shared_capacity.append(dict(roles=roles, available=len(set().union(*(pools[key] for key in roles))),
                                        required=sum(quotas[key] for key in roles)))
    picks = witness(pools, quotas, support, images, root, hashes, target['minimum_proxy_annotations_per_size_per_fold'])
    summary = {role: dict(images=len(pool), required=quotas[role], missing_files=missing[role],
                          annotations_by_size={size: sum(support[source][size] for source in pool) for size in SIZES})
               for role, pool in pools.items()}
    return dict(source_capacity=summary, eligible_sources={key: sorted(pool) for key, pool in pools.items()},
                joint_source_capacity=shared_capacity, witness=picks,
                historical_pool_sources=len(base_eligible), historical_training_source_exclusions=len(exclusions & images.keys()),
                additional_pool_exclusions=len(exclusions & base_eligible), known_excluded_content_hashes=len(hashes),
                witness_passed=all(item['source_and_known_content_feasible'] for item in picks.values()),
                final_seal=False, historical_content_scope=inputs['scope'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = checked(args.inputs, args.inputs_sha256)
    plan = checked(**inputs['plan'])
    if (plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
            plan['budget']['optimizer_updates']) != ('s-owodb', 1, False, 0, 0):
        raise ValueError('Expected the registered S Task 1 CPU inventory')
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, dict(state='complete', formal=False, plan_sha256=inputs['plan']['sha256'],
                                 inputs_sha256=args.inputs_sha256, model_forwards=0, optimizer_updates=0,
                                 **inventory(plan, inputs)))


if __name__ == '__main__':
    main()
