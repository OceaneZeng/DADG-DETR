"""Seal M Task 1 fit and holdout roles for the paired classification-loss diagnostic."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import subset, write_json


def audit_roles(plan, output, plan_sha):
    if (plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 1, False):
        raise ValueError('Expected a diagnostic M Task 1 roster plan')
    manifest_pin = plan['inputs']['manifest']
    manifest_path = Path(manifest_pin['path']).resolve()
    checked(**manifest_pin)
    manifest, files = stage_files(manifest_path, 0)
    release = read_json(files['increment_train'])
    test = read_json(files['full_val'])
    history = checked(**plan['inputs']['exclusions'])
    if history['manifest_sha256'] != manifest_pin['sha256']:
        raise ValueError('Exclusions are bound to a different protocol manifest')
    classes = set(manifest['stages'][0]['classes'])
    official = {row['owod_source_id']: row for row in release['images']}
    author = {row['owod_source_id']: row for row in test['images']}
    if (manifest['schema_version'] != 3 or manifest['protocol'] != 'm-owodb'
            or set(official) != set(manifest['splits']['t1_train'])
            or set(author) != set(manifest['evaluation']['image_source_ids'])
            or len(official) != len(release['images']) or len(author) != len(test['images'])):
        raise ValueError('Official release identities changed')

    protected = dict(author)
    excluded_counts = {'author_test': len(author)}
    for role, sources in history['source_ids_by_role'].items():
        if not set(sources) <= official.keys() or len(sources) != len(set(sources)):
            raise ValueError(f'Invalid historical exclusion identities: {role}')
        protected.update({source: official[source] for source in sources})
        excluded_counts[role] = len(sources)

    by_id = {row['id']: source for source, row in official.items()}
    labels = defaultdict(set)
    if len(by_id) != len(official):
        raise ValueError('Duplicate image IDs in the released cohort')
    for row in release['annotations']:
        category = row['category_id']
        if category not in classes:
            raise ValueError('Task 1 release exposes a future class')
        if min(row['bbox'][2:]) > 0 and not any(row.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
            labels[by_id[row['image_id']]].add(category)

    root = resolve_image_root(manifest_path, manifest)
    occupied_hashes = {file_sha256(root / row['file_name']) for row in protected.values()}
    eligible = {source for source in official.keys() - protected.keys() if labels[source]}
    roles = {}
    holdout_only = plan.get('holdout_only', False)
    capacity_only = plan.get('capacity_only', False)
    if capacity_only and not holdout_only:
        raise ValueError('A capacity-only plan must specify the two holdout roles')
    role_order = ('panel-a', 'panel-b') if holdout_only else ('panel-a', 'panel-b', 'fit')
    if set(plan['roles']) != set(role_order):
        raise ValueError('Expected the registered M Task 1 roster roles')
    if holdout_only:
        # Count distinct available bytes per class. Aliases with the same bytes
        # can contribute at most one image to either collection of holdouts.
        by_digest = defaultdict(set)
        for source in sorted(eligible):
            digest = file_sha256(root / official[source]['file_name'])
            if digest not in occupied_hashes:
                by_digest[digest].update(labels[source])
        support = Counter(category for categories in by_digest.values() for category in categories)
        images_needed = sum(plan['roles'][role]['images'] for role in role_order)
        minimum = sum(plan['roles'][role]['min_ordinary_images_per_class'] for role in role_order)
        insufficient = {category: support[category] for category in sorted(classes) if support[category] < minimum}
        capacity = dict(distinct_candidate_images=len(by_digest), images_needed=images_needed,
                        ordinary_distinct_images_by_class={category: support[category] for category in sorted(classes)},
                        minimum_ordinary_images_per_class=minimum, insufficient_classes=insufficient,
                        excluded_source_ids=len(protected), excluded_distinct_hashes=len(occupied_hashes))
        print(f'Available disjoint training images: {len(by_digest)}/{images_needed}', flush=True)
        blocked = bool(insufficient) or len(by_digest) < images_needed
        if capacity_only or blocked:
            state = 'blocked' if blocked else 'capacity_measured'
            write_json(output / 'materialization.json', dict(state=state, capacity_only=capacity_only,
                       reason='insufficient_disjoint_source_capacity' if blocked else 'source_capacity_upper_bound_only',
                       formal=False, plan_sha256=plan_sha, manifest_sha256=manifest_pin['sha256'],
                       exclusion_sha256=plan['inputs']['exclusions']['sha256'], optimizer_updates=0,
                       model_forwards=0, capacity=capacity))
            return
    for role in role_order:
        budget = plan['roles'][role]
        order = sorted(eligible, key=lambda source: (
            sha256(f'{plan["seed"]}:{role}:{source}'.encode()).digest(), source))
        picked, support = {}, Counter()

        def admit(source):
            if source in picked:
                return
            row = official[source]
            path = root / row['file_name']
            if not path.is_file() or path.stem != source or not path.stat().st_size:
                raise ValueError(f'Invalid official source file: {path}')
            digest = file_sha256(path)
            if digest in occupied_hashes:
                return
            occupied_hashes.add(digest)
            picked[source] = digest
            support.update(labels[source])

        minimum = budget['min_ordinary_images_per_class']
        availability = Counter(category for source in order for category in labels[source])
        for category in sorted(classes, key=lambda cat: (availability[cat], cat)):
            for source in order:
                if support[category] >= minimum:
                    break
                if category in labels[source]:
                    admit(source)
        for source in order:
            if len(picked) >= budget['images']:
                break
            admit(source)
        if len(picked) != budget['images'] or any(support[category] < minimum for category in classes):
            if holdout_only:
                write_json(output / 'materialization.json', dict(state='blocked', reason='could_not_allocate_disjoint_roles',
                           formal=False, plan_sha256=plan_sha, manifest_sha256=manifest_pin['sha256'],
                           exclusion_sha256=plan['inputs']['exclusions']['sha256'], optimizer_updates=0,
                           model_forwards=0, capacity=capacity, blocked_role=role, selected=len(picked),
                           target_images=budget['images'], available_with_matching_class=dict(availability),
                           selected_support_by_class={category: support[category] for category in sorted(classes)}))
                return
            raise ValueError(f'Insufficient sealed budget or class coverage: {role}')
        eligible.difference_update(picked)
        payload = subset(release, picked, classes)
        payload['categories'] = [row for row in payload['categories'] if row['id'] in classes]
        destination = output / f'{role}.json'
        write_json(destination, payload)
        sources = [row['owod_source_id'] for row in payload['images']]
        roles[role] = dict(path=str(destination), sha256=file_sha256(destination), images=len(sources),
                           source_ids=sources, image_ids=[row['id'] for row in payload['images']],
                           image_sha256=[picked[source] for source in sources],
                           ordinary_image_count_by_class=dict(support))
        print(f'{role}: {len(sources)} images and {len(payload["annotations"])} released annotations sealed', flush=True)

    write_json(output / 'materialization.json', dict(state='complete', formal=False,
               plan_sha256=plan_sha, manifest_sha256=manifest_pin['sha256'],
               exclusion_sha256=plan['inputs']['exclusions']['sha256'], excluded_counts=excluded_counts,
               historical_fit_use_possible=True, final_independent_qualification=False,
               model_forwards=0, optimizer_updates=0, roles=roles))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if (args.output / 'materialization.json').exists():
            raise FileExistsError(args.output / 'materialization.json')
        audit_roles(plan, args.output, args.plan_sha256)


if __name__ == '__main__':
    main()
