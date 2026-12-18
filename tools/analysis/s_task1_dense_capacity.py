"""Inventory independent official training-source panels for the frozen S Task 1 folds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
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


def capacity_inputs(plan, inputs):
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
    if (len({row['id'] for row in release['images']}) != len(release['images']) or len(images) != len(release['images'])
            or images.keys() != set(manifest['splits']['t1_train'])):
        raise ValueError('Released image identities differ from the author Task 1 training list')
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
    return manifest, release, roster, base_eligible, exclusions, hashes


def box_size(annotation):
    width, height = annotation['bbox'][2:]
    area = width * height
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def inventory(plan, inputs):
    manifest, release, roster, base_eligible, exclusions, hashes = capacity_inputs(plan, inputs)
    classes = set(manifest['stages'][0]['classes'])
    root = resolve_image_root(Path(plan['inputs']['manifest']['path']).resolve(), manifest)
    images = {row['owod_source_id']: row for row in release['images']}
    by_id = {row['id']: row['owod_source_id'] for row in release['images']}
    eligible = base_eligible - exclusions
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
            support[source][box_size(annotation)] += 1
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


def exclusion_fingerprint(group, source_images, root, candidates):
    digest = sha256()
    for index, (source, image) in enumerate(sorted(source_images.items()), 1):
        fingerprint = file_sha256(root / image['file_name'])
        if fingerprint in candidates:
            raise ValueError(f'Image-content collision between {group} source {source} and candidate {candidates[fingerprint]}')
        digest.update(f'{source} {fingerprint}\n'.encode())
        if index % 2048 == 0 or index == len(source_images):
            print(f'{group}: verified {index}/{len(source_images)} images', flush=True)
    return dict(images=len(source_images), fingerprint_list_sha256=digest.hexdigest())


def seal_panels(plan, inputs, seal_plan, capacity, output):
    manifest, release, roster, historical, exclusions, known_hashes = capacity_inputs(plan, inputs)
    stage = manifest['stages'][0]
    expected_test = (Path(plan['inputs']['manifest']['path']).parent / stage['files']['full_val']).as_posix()
    if seal_plan['author_test_images'] != dict(path=expected_test, sha256=stage['sha256']['full_val']):
        raise ValueError('Changed author test image input binding')
    test = {row['owod_source_id']: row for row in checked(**seal_plan['author_test_images'])['images']}
    if test.keys() != set(manifest['evaluation']['image_source_ids']):
        raise ValueError('Author test image metadata and manifest disagree')
    root = resolve_image_root(Path(plan['inputs']['manifest']['path']).resolve(), manifest)
    images = {row['owod_source_id']: row for row in release['images']}
    by_image = defaultdict(list)
    for ann in release['annotations']:
        by_image[ann['image_id']].append(ann)
    selected, candidates, materials = set(), {}, {}
    target = plan['capacity_target']
    for fold, spec in roster['folds'].items():
        for role, categories, quota in zip(ROLES, (spec['visible'], spec['masked_proxy']),
                                           (target['visible_images_per_fold'], target['proxy_images_per_fold']), strict=True):
            key = f'{fold}/{role}'
            records = capacity['witness'][key]['images']
            sources = {record['source_id'] for record in records}
            if len(records) != quota or len(sources) != quota or sources & (selected | exclusions):
                raise ValueError(f'Invalid witness image identities in {key}')
            if not sources <= historical or not sources <= set(capacity['eligible_sources'][key]):
                raise ValueError(f'Changed witness role in {key}')
            selected.update(sources)
            for record in records:
                source, expected = record['source_id'], record['image_sha256']
                fingerprint = file_sha256(root / images[source]['file_name'])
                if fingerprint != expected or fingerprint in candidates or fingerprint in known_hashes:
                    raise ValueError(f'Changed or overlapping witness bytes in {key}: {source}')
                candidates[fingerprint] = source
            members = sorted((images[source] for source in sources), key=lambda row: row['id'])
            anns = sorted((ann for row in members for ann in by_image[row['id']]), key=lambda row: row['id'])
            if not anns or any(ann['category_id'] not in categories for ann in anns):
                raise ValueError(f'Changed witness class purity in {key}')
            ordinary = [ann for ann in anns if not any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore'))]
            sizes = Counter(map(box_size, ordinary))
            if role == 'proxy_holdout' and any(sizes[size] < target['minimum_proxy_annotations_per_size_per_fold'] for size in SIZES):
                raise ValueError(f'Changed witness size support in {key}')
            materials[key] = (members, anns, set(categories), sizes, Counter(ann['category_id'] for ann in ordinary))
    if len(selected) != len(candidates) or selected & test.keys():
        raise ValueError('Prospective panel image identities or bytes overlap')
    excluded_train = {source: image for source, image in images.items() if source not in historical or source in exclusions}
    closed = dict(train=exclusion_fingerprint('excluded training', excluded_train, root, candidates),
                  test=exclusion_fingerprint('author test', test, root, candidates))
    digests = {source: fingerprint for fingerprint, source in candidates.items()}
    sealed = {}
    for fold in roster['folds']:
        for role in ROLES:
            key = f'{fold}/{role}'
            members, anns, labels, sizes, counts = materials[key]
            destination = output.parent / f'{fold}-{role}.json'
            cats = [row for row in release['categories'] if row['id'] in labels]
            write_json(destination, dict(release, images=members, annotations=anns, categories=cats))
            sources = [row['owod_source_id'] for row in members]
            sealed[key] = dict(path=str(destination), sha256=file_sha256(destination), images=len(members),
                               image_ids=[row['id'] for row in members], source_ids=sources, annotations=len(anns),
                               image_sha256=[digests[source] for source in sources], size_support=dict(sizes),
                               ordinary_class_support=dict(counts))
        paths = [sealed[f'{fold}/{role}'] for role in ROLES]
        panels = [checked(record['path'], record['sha256']) for record in paths]
        merged = {key: sorted(panels[0][key] + panels[1][key], key=lambda row: row['id'])
                  for key in ('images', 'annotations', 'categories')}
        destination = output.parent / f'{fold}-holdout.json'
        write_json(destination, dict(release, **merged))
        sources = [row['owod_source_id'] for row in merged['images']]
        sealed[f'{fold}/holdout'] = dict(path=str(destination), sha256=file_sha256(destination), images=len(sources),
                                         image_ids=[row['id'] for row in merged['images']], source_ids=sources,
                                         image_sha256=[digests[source] for source in sources])
    return dict(folds=sealed, exclusions=closed, witness_images=len(selected), content_disjoint=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seal-plan', type=Path)
    parser.add_argument('--seal-plan-sha256')
    parser.add_argument('--capacity-result', type=Path)
    args = parser.parse_args()
    seal_args = (args.seal_plan, args.seal_plan_sha256, args.capacity_result)
    if any(seal_args) and not all(seal_args):
        parser.error('Sealing requires its registered plan, digest and capacity result')
    inputs = checked(args.inputs, args.inputs_sha256)
    plan = checked(**inputs['plan'])
    if (plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
            plan['budget']['optimizer_updates']) != ('s-owodb', 1, False, 0, 0):
        raise ValueError('Expected the registered S Task 1 CPU inventory')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.seal_plan is not None:
        seal_plan = checked(args.seal_plan, args.seal_plan_sha256)
        capacity = checked(args.capacity_result, seal_plan['cpu_inventory']['sha256'])
        if (seal_plan['protocol'], seal_plan['task'], seal_plan['formal'], seal_plan['inventory_inputs']['sha256'],
                capacity['inputs_sha256'], capacity['plan_sha256'], capacity['state'], capacity['witness_passed']) != (
                's-owodb', 1, False, args.inputs_sha256, args.inputs_sha256, inputs['plan']['sha256'], 'complete', True):
            raise ValueError('Expected the registered byte-seal scope and a passing capacity witness')
        result = seal_panels(plan, inputs, seal_plan, capacity, args.output)
        write_json(args.output, dict(state='complete', formal=False, seal_plan_sha256=args.seal_plan_sha256,
                                    capacity_sha256=seal_plan['cpu_inventory']['sha256'], model_forwards=0,
                                    optimizer_updates=0, **result))
        return
    write_json(args.output, dict(state='complete', formal=False, plan_sha256=inputs['plan']['sha256'],
                                 inputs_sha256=args.inputs_sha256, model_forwards=0, optimizer_updates=0,
                                 **inventory(plan, inputs)))


if __name__ == '__main__':
    main()
