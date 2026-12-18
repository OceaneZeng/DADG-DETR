"""Inventory or seal independent M Task 2 panels for a size-specific readout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary, protected_files
from tools.owod.diagnostics.prepare_m_task2_diagnostic_rosters import parent_sources
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


SIZES = ('small', 'medium', 'large')


def box_size(annotation):
    width, height = annotation['bbox'][2:]
    area = width * height
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def protected_roles(scoring, old_panels, root, protected):
    groups = dict(protected)
    for role, reference in scoring['fit_inputs'].items():
        payload = checked(reference['path'], reference['sha256'])
        if len(payload['images']) != reference['images']:
            raise ValueError(f'Changed sealed fit role: {role}')
        groups[role] = [(row['owod_source_id'], root / row['file_name']) for row in payload['images']]
    scored = {}
    for panel, row in old_panels['folds'].items():
        payload = checked(row['path'], row['sha256'])
        names = row['sources_and_fingerprints']
        if len(payload['images']) != row['images'] or set(names) != {item['owod_source_id'] for item in payload['images']}:
            raise ValueError(f'Changed old scored role: {panel}')
        groups[panel] = [(item['owod_source_id'], root / item['file_name']) for item in payload['images']]
        scored.update(names)
    return groups, scored


def witness(support, capacity, available, seed):
    panels, used = {}, set()
    minima = dict(small=capacity['minimum_ordinary_small_targets_per_panel'],
                  medium_or_large=capacity['minimum_ordinary_medium_or_large_targets_per_panel'])
    limit = capacity['maximum_images_per_panel']
    for number in range(capacity['panels']):
        panel = f'panel-{chr(ord("a") + number)}'
        selected, counts = {}, Counter()
        order = sorted(support, key=lambda source: sha256(f'{seed}/{panel}/{source}'.encode()).digest())
        for stratum, minimum in minima.items():
            bins = ('small',) if stratum == 'small' else ('medium', 'large')
            for source in order:
                if sum(counts[size] for size in bins) >= minimum or len(selected) >= limit:
                    break
                if source in used or not any(support[source][size] for size in bins):
                    continue
                fingerprint = available(source)
                if fingerprint is not None:
                    selected[source] = fingerprint
                    counts.update(support[source])
                    used.add(source)
        panels[panel] = dict(images=len(selected), counts={size: counts[size] for size in SIZES},
                             witness_source_and_sha256=selected,
                             passed=counts['small'] >= minima['small']
                             and counts['medium'] + counts['large'] >= minima['medium_or_large'])
    return panels


def role_inputs(plan, inputs):
    for key, preregistered in (('geometry_result', 'stage_result'), ('scoring_plan', 'scoring_plan'),
                              ('old_panels', 'prior_holdout_materialization')):
        if inputs[key]['sha256'] != plan[preregistered]['sha256']:
            raise ValueError(f'Changed preregistered source binding: {key}')
    geometry = checked(**inputs['geometry_result'])
    scoring = checked(**inputs['scoring_plan'])
    preflight = checked(**inputs['historical_role_plan'])
    old_panels = checked(**inputs['old_panels'])
    history = checked(**inputs['history'])
    manifest_ref = scoring['data_manifest']
    manifest = checked(**manifest_ref)
    stage = manifest['stages'][1]
    if ((manifest['schema_version'], manifest['protocol']) != (3, 'm-owodb') or manifest_ref != preflight['source_manifest']
            or geometry['plan_sha256'] != inputs['scoring_plan']['sha256'] or geometry['qualifying_directions']
            or old_panels['plan_sha256'] != inputs['historical_role_plan']['sha256']
            or old_panels['historical_role_input_sha256'] != inputs['history']['sha256']
            or history['audit_sha256'] != preflight['frozen_score_audit']['sha256']):
        raise ValueError('Expected the verified M Task 2 release, geometry archive and role history')
    manifest_path = Path(manifest_ref['path']).resolve()
    root = resolve_image_root(manifest_path, manifest)
    release = checked(manifest_path.parent / stage['files']['increment_train'], stage['sha256']['increment_train'])
    images = {row['owod_source_id']: row for row in release['images']}
    by_id = {row['id']: row['owod_source_id'] for row in release['images']}
    if len(by_id) != len(images) or len(images) != len(release['images']) or images.keys() != set(manifest['splits']['t2_train']):
        raise ValueError('Official M Task 2 increment identities differ from the serialized release')
    protected = parent_sources(manifest, root, dict(manifest=manifest_ref, **scoring['parent']))
    protected, scored = protected_roles(scoring, old_panels, root, protected)
    historical = history['sources_and_fingerprints']
    excluded = {alias(source) for source in historical}
    excluded.update(alias(source) for rows in protected.values() for source, _ in rows)
    return release, images, root, set(stage['classes']), protected, historical, scored, excluded


def inventory(plan, inputs, seed):
    release, images, root, current, protected, historical, scored, excluded = role_inputs(plan, inputs)
    by_id = {row['id']: row['owod_source_id'] for row in release['images']}
    candidates = {source for source in images if alias(source) not in excluded}
    support = defaultdict(Counter)
    for annotation in release['annotations']:
        source = by_id[annotation['image_id']]
        if source not in candidates or annotation['category_id'] not in current or not ordinary(annotation):
            continue
        support[source][box_size(annotation)] += 1
    supply = sum(support.values(), Counter())
    common = dict(candidate_images=len(support), ordinary_counts={size: supply[size] for size in SIZES},
                  exact_and_alias_exclusions=len(excluded), protected_roles={key: len(rows) for key, rows in protected.items()})
    by_size, missing = protected_files(root, Path(inputs['coco_root']), protected, historical)
    if missing:
        return dict(common, state='blocked', reason='historical_image_content_unresolved', missing_sources=missing)
    print(f'Checking bytes for size-support witnesses among {len(support)} official Current source images', flush=True)
    used_digests = {digest for fingerprints in historical.values() for digest in fingerprints}
    used_digests.update(scored.values())
    byte_hashes = {}

    def available(source):
        if source not in byte_hashes:
            path = root / images[source]['file_name']
            used_digests.update(file_sha256(item) for item in by_size.pop(path.stat().st_size, []))
            byte_hashes[source] = file_sha256(path)
        digest = byte_hashes[source]
        if digest in used_digests:
            return None
        used_digests.add(digest)
        return digest

    panels = witness(support, plan['capacity'], available, seed)
    return dict(common, state='complete', panels=panels, witness_passed=all(row['passed'] for row in panels.values()),
                final_seal=False)


def seal_panels(plan, inputs, capacity, output):
    release, images, root, current, protected, historical, scored, excluded = role_inputs(plan, inputs)
    if not {'author_test', 'parent_task1_training_and_gnn', 'increment', 'balanced_finetune'} <= protected.keys():
        raise ValueError('Missing a required parent, fit or author test role')
    bins = plan['capacity']
    panels = capacity['panels']
    if bins['panels'] != 2 or set(panels) != {'panel-a', 'panel-b'}:
        raise ValueError('Expected the two registered capacity witnesses')
    by_image = defaultdict(list)
    for ann in release['annotations']:
        if ann['category_id'] in current:
            by_image[ann['image_id']].append(ann)
    by_size, missing = protected_files(root, Path(inputs['coco_root']), protected, historical)
    if missing:
        raise ValueError(f'Historical image content unresolved: {missing}')
    protected_hashes = {digest for fingerprints in historical.values() for digest in fingerprints}
    protected_hashes.update(scored.values())
    seen_sources, seen_hashes, materials = set(), set(), {}
    for panel, row in sorted(panels.items()):
        witness_rows = row['witness_source_and_sha256']
        sources = {alias(source) for source in witness_rows}
        if (not row['passed'] or not len(sources) == len(witness_rows) == row['images'] <= bins['maximum_images_per_panel']
                or sources & (seen_sources | excluded) or not witness_rows.keys() <= images.keys()):
            raise ValueError(f'Changed or overlapping witness identities: {panel}')
        seen_sources.update(sources)
        for source, expected in sorted(witness_rows.items()):
            image = root / images[source]['file_name']
            protected_hashes.update(file_sha256(path) for path in by_size.pop(image.stat().st_size, []))
            fingerprint = file_sha256(image)
            if fingerprint != expected or fingerprint in protected_hashes or fingerprint in seen_hashes:
                raise ValueError(f'Changed or overlapping witness bytes in {panel}: {source}')
            seen_hashes.add(fingerprint)
        members = [images[source] for source in sorted(witness_rows)]
        annotations = sorted((ann for image in members for ann in by_image[image['id']]), key=lambda ann: ann['id'])
        ordinary_rows = [ann for ann in annotations if ordinary(ann)]
        counts = Counter(map(box_size, ordinary_rows))
        size_support = {size: counts[size] for size in SIZES}
        if (size_support != row['counts'] or counts['small'] < bins['minimum_ordinary_small_targets_per_panel']
                or counts['medium'] + counts['large'] < bins['minimum_ordinary_medium_or_large_targets_per_panel']):
            raise ValueError(f'Changed Current size support in {panel}')
        materials[panel] = members, annotations, size_support, witness_rows

    categories = [row for row in release['categories'] if row['id'] in current]
    if {row['id'] for row in categories} != current:
        raise ValueError('Changed Current category list in release')
    sealed = {}
    for panel, (members, annotations, counts, witnesses) in materials.items():
        path = output.parent / f'{panel}.json'
        write_json(path, dict(release, images=members, annotations=annotations, categories=categories))
        sealed[panel] = dict(path=str(path), sha256=file_sha256(path), images=len(members), annotations=len(annotations),
                             ordinary_counts=counts, sources_and_fingerprints=witnesses)
    return dict(state='complete', final_seal=True, folds=sealed, current_class_ids=sorted(current),
                protected_roles={key: len(rows) for key, rows in protected.items()},
                historical_sources=len(historical), content_disjoint=True)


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
        parser.error('Sealing requires the registered plan, its digest and the capacity result')
    inputs = checked(args.inputs, args.inputs_sha256)
    plan = checked(**inputs['plan'])
    budget = plan['budget']
    if (plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'], budget['optimizer_updates']) != (
            'm-owodb', 2, False, 0, 0) or args.output.exists():
        raise ValueError('Expected a new output for the registered CPU inventory')
    if args.seal_plan:
        seal = checked(args.seal_plan, args.seal_plan_sha256)
        capacity_sha = seal['capacity_result']['sha256']
        capacity = checked(args.capacity_result, capacity_sha)
        if ((seal['protocol'], seal['task'], seal['formal'], seal['budget']['model_forwards'],
             seal['budget']['optimizer_updates'], seal['budget']['rtx3090_count']) != ('m-owodb', 2, False, 0, 0, 0)
                or seal['capacity_input_map']['sha256'] != args.inputs_sha256
                or capacity['inputs_sha256'] != args.inputs_sha256 or capacity['plan_sha256'] != inputs['plan']['sha256']
                or capacity['state'] != 'complete' or not capacity['witness_passed'] or capacity['final_seal']):
            raise ValueError('Expected the registered seal plan and a passing unsealed capacity witness')
        summary = seal_panels(plan, inputs, capacity, args.output)
        summary.update(seal_plan_sha256=args.seal_plan_sha256, capacity_sha256=capacity_sha)
    else:
        summary = inventory(plan, inputs, inputs['plan']['sha256'])
    write_json(args.output, dict(formal=False, model_forwards=0, optimizer_updates=0,
                                 plan_sha256=inputs['plan']['sha256'], inputs_sha256=args.inputs_sha256, **summary))
    print(f'{summary["state"]}: {args.output}', flush=True)


if __name__ == '__main__':
    main()
