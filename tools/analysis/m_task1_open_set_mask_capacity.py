"""Check author-training capacity for a prospective masked M Task 1 comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import subset, write_json


def choose(pool, support, classes, budget, minimum, available, seed):
    order = sorted(pool, key=lambda source: (sha256(f'{seed}:{source}'.encode()).digest(), source))
    supply = sum((support[source] for source in pool), Counter())
    counts, chosen = Counter(), {}

    def admit(source):
        if len(chosen) < budget and source not in chosen and (digest := available(source)):
            chosen[source] = digest
            counts.update(support[source])

    for category in sorted(classes, key=lambda category: (supply[category], category)):
        for source in order:
            if counts[category] >= minimum or len(chosen) >= budget:
                break
            if support[source][category]:
                admit(source)
    for source in order:
        if len(chosen) >= budget:
            break
        admit(source)
    counts = {category: counts[category] for category in sorted(classes)}
    return chosen, dict(images=len(chosen), eligible_sources=len(pool), requested_images=budget,
                        ordinary_instances=counts, metadata_supply={category: supply[category]
                                                                    for category in sorted(classes)},
                        passed=len(chosen) == budget and all(count >= minimum for count in counts.values()))


def source_hashes(root, rows, label):
    hashes = set()
    for index, row in enumerate(rows, 1):
        hashes.add(file_sha256(root / row['file_name']))
        if index % 2048 == 0 or index == len(rows):
            print(f'{label} image hashes: {index}/{len(rows)}', flush=True)
    return hashes


def materialize_roles(release, picks, directory):
    roles = {}
    for key, (classes, sources) in picks.items():
        cohort = subset(release, sources, set(classes))
        cohort['categories'] = [row for row in cohort['categories'] if row['id'] in classes]
        path = directory / (key.replace('/', '-') + '.json')
        write_json(path, cohort)
        ordered = [row['owod_source_id'] for row in cohort['images']]
        roles[key] = dict(path=str(path), sha256=file_sha256(path), images=len(ordered), source_ids=ordered,
                          image_ids=[row['id'] for row in cohort['images']], image_sha256=[sources[src] for src in ordered])
    return roles


def seal_witness(plan, destination, digest):
    binding = plan['official_manifest']
    manifest_path = Path(binding['path']).resolve()
    checked(**binding)
    manifest, files = stage_files(manifest_path, 0)
    witness = checked(**plan['capacity_witness'])
    expected = ('m-owodb', 'capacity_verified', False, binding['sha256'], True, plan['masks'])
    observed = (manifest['protocol'], witness['state'], witness['formal'], witness['manifest_sha256'],
                witness['groups_disjoint_by_source_and_sha256'], witness['masks'])
    if observed != expected:
        raise ValueError('Changed protocol or independent capacity witness')
    mixed_proxy_fold = plan.get('mixed_proxy_fold')
    if mixed_proxy_fold != witness.get('mixed_proxy_fold'):
        raise ValueError('Changed mixed proxy scope of the capacity witness')
    root = resolve_image_root(manifest_path, manifest)
    release = read_json(files['increment_train'])
    images = {row['owod_source_id']: row for row in release['images']}
    if images.keys() != set(manifest['splits']['t1_train']) or len(images) != len(release['images']):
        raise ValueError('Changed official Task 1 source identities')
    order = manifest['stages'][0]['classes']
    author_alias = {alias(src) for src in manifest['evaluation']['image_source_ids']}
    cap = plan['capacity']
    minimum = cap['minimum_ordinary_holdout_instances_per_class_in_its_role']
    used_ids, used_bytes, picks = set(), set(), {}
    for fold, mask in plan['masks'].items():
        for kind in ('fit', 'visible_holdout', 'proxy_holdout'):
            key = f'{fold}/{kind}'
            record = witness['witnesses'][key]
            sources = dict(zip(record['source_ids'], record['image_sha256'], strict=True))
            evidence = witness['evidence'][key]
            if not evidence['passed'] or len(sources) != cap[f'{kind}_images_per_fold']:
                raise ValueError(f'Changed witness budget: {key}')
            if kind != 'fit' and min(evidence['ordinary_instances'].values()) < minimum:
                raise ValueError(f'Insufficient sealed class support: {key}')
            for source, image_hash in sources.items():
                source_id = alias(source)
                if (source_id in author_alias or source_id in used_ids or image_hash in used_bytes
                        or file_sha256(root / images[source]['file_name']) != image_hash):
                    raise ValueError(f'Changed source identity or content: {key}/{source}')
                used_ids.add(source_id)
                used_bytes.add(image_hash)
            classes = [category for category in order if category not in mask] if kind == 'proxy_holdout' else mask
            if fold == mixed_proxy_fold and kind == 'proxy_holdout':
                classes = order
            picks[key] = classes, sources
            print(f'{key}: verified {len(sources)} exact witness images', flush=True)
    roles = materialize_roles(release, picks, destination.parent)
    return dict(state='complete', formal=False, plan_sha256=digest, manifest_sha256=binding['sha256'],
                masks=plan['masks'], roles=roles, capacity_witness=plan['capacity_witness'],
                groups_disjoint_by_source_and_sha256=True, final_independent_qualification=False,
                model_forwards=0, optimizer_updates=0,
                **({'mixed_proxy_fold': mixed_proxy_fold} if mixed_proxy_fold else {}))


def audit(plan, comparison, old, destination, digest):
    binding = plan['official_manifest']
    manifest_path = Path(binding['path']).resolve()
    checked(**binding)
    manifest, files = stage_files(manifest_path, 0)
    history = checked(**plan['previous_preflight_exclusions'])
    if (manifest['protocol'], manifest['schema_version'], comparison['formal'], comparison['passed'],
            comparison['unknown_labels_available'], old['manifest_sha256'],
            history['manifest_sha256']) != ('m-owodb', 3, False, True, False, binding['sha256'], binding['sha256']):
        raise ValueError('Changed schema-3 protocol or known-only diagnostic evidence')
    order = manifest['stages'][0]['classes']
    if len(order) != 20 or len(set(order)) != 20 or old['state'] != 'complete':
        raise ValueError('Changed M Task 1 class order or audited role history')
    root = resolve_image_root(manifest_path, manifest)
    release = read_json(files['increment_train'])
    test = read_json(files['full_val'])
    images = {row['owod_source_id']: row for row in release['images']}
    author = {row['owod_source_id']: row for row in test['images']}
    if (images.keys() != set(manifest['splits']['t1_train']) or len(images) != len(release['images'])
            or author.keys() != set(manifest['evaluation']['image_source_ids']) or len(author) != len(test['images'])):
        raise ValueError('Changed author image roles')
    by_id = {row['id']: source for source, row in images.items()}
    if len(by_id) != len(images):
        raise ValueError('Duplicate official training image IDs')
    present, support = defaultdict(set), defaultdict(Counter)
    for ann in release['annotations']:
        source, category = by_id[ann['image_id']], ann['category_id']
        if category not in order:
            raise ValueError('The training release contains an unreleased class')
        present[source].add(category)
        if ordinary(ann):
            support[source][category] += 1

    history_sources = {source for group in history['source_ids_by_role'].values() for source in group}
    for role in old['roles'].values():
        history_sources.update(role['source_ids'])
    historical_paths = sorted(history_sources)
    history_hashes = set()
    if prior_binding := plan.get('previous_masked_materialization'):
        prior = checked(**prior_binding)
        if (prior['state'], prior['formal'], prior['manifest_sha256'], prior['groups_disjoint_by_source_and_sha256']) != (
                'complete', False, binding['sha256'], True):
            raise ValueError('Changed prior masked-cohort receipt')
        for receipt in (old, prior):
            for role in receipt['roles'].values():
                if not len(role['source_ids']) == len(role['image_sha256']) == role['images']:
                    raise ValueError('Incomplete source history in cohort receipt')
                history_sources.update(role['source_ids'])
                history_hashes.update(role['image_sha256'])
    if not history_sources <= images.keys():
        raise ValueError('A historical Task 1 source cannot be verified against the official training role')
    author_alias = {alias(source) for source in author}
    author_hashes = source_hashes(root, list(author.values()), 'Author-test exclusion')
    history_alias = {alias(source) for source in history_sources}
    history_hashes.update(source_hashes(root, [images[source] for source in historical_paths], 'Historical'))
    print(f'Quarantined {len(author)} author-test and {len(history_sources)} documented historical sources', flush=True)

    masks = plan.get('masks', dict(visible_even=order[::2], visible_odd=order[1::2]))
    if (tuple(masks) != ('visible_even', 'visible_odd')
            or any(len(mask) != 10 or mask != [category for category in order if category in mask]
                   for mask in masks.values())
            or set(masks['visible_even']) | set(masks['visible_odd']) != set(order)):
        raise ValueError('Expected complementary masks in the official M Task 1 class order')
    pools = {fold: {source for source in support if present[source] <= set(classes)} for fold, classes in masks.items()}
    mixed_proxy_fold = plan.get('mixed_proxy_fold')
    if mixed_proxy_fold is not None and (mixed_proxy_fold not in masks or not plan.get('inventory_only')):
        raise ValueError('Register one mixed proxy role in a capacity-only plan')
    used_ids, used_bytes, fingerprints = set(), set(), {}
    picks, evidence = {}, {}
    cap = plan['capacity']
    for kind in ('visible_holdout', 'proxy_holdout', 'fit'):
        for fold, visible in masks.items():
            classes = visible if kind != 'proxy_holdout' else [category for category in order if category not in visible]
            pool_key = fold if kind != 'proxy_holdout' else next(key for key in masks if key != fold)
            eval_role = kind != 'fit'
            allowed_pool = pools[pool_key]
            mixed_pool = set()
            if fold == mixed_proxy_fold and kind == 'proxy_holdout':
                visible_classes, proxy_classes = set(visible), set(classes)
                mixed_pool = {source for source, counts in support.items()
                              if visible_classes.intersection(counts) and proxy_classes.intersection(counts)}
                allowed_pool = allowed_pool | mixed_pool
            sources = allowed_pool - author.keys()
            excluded_alias = author_alias | history_alias if eval_role else author_alias
            excluded_bytes = author_hashes | history_hashes if eval_role else author_hashes
            sources = {source for source in sources if alias(source) not in excluded_alias | used_ids}
            key = f'{fold}/{kind}'

            def available(source):
                if alias(source) in used_ids:
                    return None
                if source not in fingerprints:
                    fingerprints[source] = file_sha256(root / images[source]['file_name'])
                sha = fingerprints[source]
                if sha in excluded_bytes or sha in used_bytes:
                    return None
                used_bytes.add(sha)
                used_ids.add(alias(source))
                return sha

            minimum = cap['minimum_ordinary_holdout_instances_per_class_in_its_role'] if eval_role else 1
            selected, receipt = choose(sources, support, classes, cap[f'{kind}_images_per_fold'], minimum,
                                       available, f'{digest}:{key}')
            if fold == mixed_proxy_fold and kind == 'proxy_holdout':
                receipt.update(mixed_sources_available=len(sources & mixed_pool),
                               mixed_sources_selected=len(selected.keys() & mixed_pool))
            picks[key] = classes, selected
            evidence[key] = receipt
            print(f'{key}: {receipt["images"]}/{receipt["requested_images"]} images', flush=True)
    report = dict(formal=False, plan_sha256=digest, manifest_sha256=binding['sha256'], masks=masks, evidence=evidence,
                  author_test_images=len(author), documented_history_images=len(history_sources),
                  model_forwards=0, optimizer_updates=0, final_independent_qualification=False)
    if mixed_proxy_fold:
        report['mixed_proxy_fold'] = mixed_proxy_fold
    if plan.get('inventory_only'):
        if not all(row['passed'] for row in evidence.values()):
            return dict(report, state='blocked', reason='registered_selection_did_not_find_a_capacity_witness')
        witnesses = {key: dict(source_ids=list(sources), image_sha256=list(sources.values()))
                     for key, (_, sources) in picks.items()}
        return dict(report, state='capacity_verified', witnesses=witnesses, groups_disjoint_by_source_and_sha256=True)
    if not all(row['passed'] for row in evidence.values()):
        return dict(report, state='blocked', reason='insufficient_registered_pure_source_capacity')
    roles = materialize_roles(release, picks, destination.parent)
    return dict(report, state='complete', roles=roles, groups_disjoint_by_source_and_sha256=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'known-comparison', 'previous-materialization', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    budget = plan['budget']
    if (plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'],
            budget['optimizer_updates'], budget['rtx3090_count']) != ('m-owodb', 1, False, 0, 0, 0):
        raise ValueError('Expected the registered M open-set capacity plan')
    previous = checked(args.previous_materialization, plan['previous_materialization']['sha256'])
    report = checked(args.known_comparison, plan['known_only_comparison']['sha256'])
    if previous['plan_sha256'] != plan['previous_role_plan']['sha256']:
        raise ValueError('Changed prior M Task 1 role plan')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.parent / 'run.lock'), timeout=0):
        if args.output.exists():
            raise FileExistsError(args.output)
        if 'capacity_witness' in plan:
            result = seal_witness(plan, args.output, args.plan_sha256)
        else:
            result = audit(plan, report, previous, args.output, args.plan_sha256)
        write_json(args.output, result)


if __name__ == '__main__':
    main()
