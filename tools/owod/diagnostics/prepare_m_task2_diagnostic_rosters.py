"""Verify the independent M Task 2 training-source panels and materialize their annotations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from filelock import FileLock

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def parent_sources(manifest, root, bindings):
    config = checked(**bindings['parent_config'])
    parent = Path(bindings['fresh_formal_parent']['path']).resolve()
    gnn = Path(bindings['parent_gnn']['path']).resolve()
    for name, path in (('fresh_formal_parent', parent), ('parent_gnn', gnn)):
        if file_sha256(path) != bindings[name]['sha256']:
            raise ValueError(f'Pinned parent artifact changed: {name}')
    if (config['owod_manifest_sha256'] != bindings['manifest']['sha256'] or config['owod_stage'] != 0
            or config['owod_phase'] != 'increment' or config['owod_screening']
            or config['owod_known_class_ids'] != manifest['stages'][0]['classes']):
        raise ValueError('Expected the completed formal Task 1 training configuration')
    calibration_file = gnn.parent / 'calibration_complete.json'
    calibration = checked(calibration_file, 'e398f9fa154438573ee73f7df10c05155e8a46098e3579a0f58aa434eebd5424')
    calibration_config_file = gnn.parent / 'run_config.json'
    calibration_args = checked(calibration_config_file, '6925afb6987f8d75fc7ed7e74e62984ceb2ceaed75b1d86442559f2a218d11b1')['arguments']
    if (calibration['stage'] != 0 or not calibration['production_ready']
            or Path(calibration['gnn_checkpoint']).resolve() != gnn
            or calibration_args['stage'] != 0 or Path(calibration_args['checkpoint']).resolve() != parent
            or Path(calibration_args['manifest']).resolve() != Path(bindings['manifest']['path']).resolve()
            or calibration_args.get('owod_screening')):
        raise ValueError('Expected a GNN calibrated only from the same official Task 1 stage')
    stage = manifest['stages'][0]
    directory = Path(bindings['manifest']['path']).parent
    fit = checked(directory / stage['files']['increment_train'], stage['sha256']['increment_train'])
    test = checked(directory / stage['files']['full_val'], stage['sha256']['full_val'])
    if {row['owod_source_id'] for row in fit['images']} != set(manifest['splits']['t1_train']):
        raise ValueError('Task 1 source identities changed')
    if {row['owod_source_id'] for row in test['images']} != set(manifest['evaluation']['image_source_ids']):
        raise ValueError('Author test identities changed')
    return {role: [(row['owod_source_id'], root / row['file_name']) for row in data['images']]
            for role, data in (('parent_task1_training_and_gnn', fit), ('author_test', test))}


def collect(payload, cohort, allowed):
    index = {row['owod_source_id']: row for row in payload['images']}
    images = [index[source] for source in cohort['source_ids']]
    ids = [row['id'] for row in images]
    if ids != cohort['image_ids'] or len(set(ids)) != len(ids):
        raise ValueError('Changed sealed image IDs')
    selected = set(ids)
    rows = [row for row in payload['annotations'] if row['image_id'] in selected]
    support = {category: set() for category in allowed}
    for row in rows:
        category = row['category_id']
        if category not in allowed:
            raise ValueError('Unexpected unbound category in diagnostic data')
        if not any(row.get(flag) for flag in ('iscrowd', 'difficult', 'ignore')):
            support[category].add(row['image_id'])
    if {str(k): len(v) for k, v in support.items()} != cohort['ordinary_image_count_by_class']:
        raise ValueError('Ordinary annotation class support changed')
    return dict(payload, images=images, annotations=rows,
                categories=[category for category in payload['categories'] if category['id'] in allowed])


def run(plan, digest, output):
    if plan['protocol'] != 'm-owodb' or plan['task'] != 2 or plan['formal']:
        raise ValueError('Expected the sealed M Task 2 diagnostic plan')
    bindings = plan['inputs']
    manifest = checked(**bindings['manifest'])
    root = resolve_image_root(Path(bindings['manifest']['path']).resolve(), manifest)
    exclusions = parent_sources(manifest, root, bindings)
    current, previous = set(plan['current']), set(plan['previous'])
    if (manifest['schema_version'] != 3 or manifest['protocol'] != 'm-owodb'
            or current != set(manifest['stages'][1]['classes']) or previous != set(manifest['stages'][0]['classes'])):
        raise ValueError('Protocol or stage classes changed')
    released = checked(**bindings['increment_release'])
    balanced = checked(**bindings['balanced_release'])
    train = collect(released, plan['fit'], current)
    cohorts = {'increment-fit': train}
    cohorts.update({label: collect(balanced, panel, previous | current) for label, panel in plan['holdout'].items()})
    if set(plan['fit']['source_ids']).intersection(image['owod_source_id'] for image in balanced['images']):
        raise ValueError('The fit roster intersects the balanced memory list')

    blocked = {source for group in exclusions.values() for source, _ in group}
    selected_by_size = defaultdict(set)
    seen_hashes = {}
    duplicate_content = []
    fingerprints = {}
    for label, payload in cohorts.items():
        fingerprints[label] = []
        for row in payload['images']:
            source = row['owod_source_id']
            if source in blocked:
                raise ValueError(f'A protected source identity occurs in the diagnostic cohorts: {source}')
            blocked.add(source)
            path = root / row['file_name']
            digest_file = file_sha256(path)
            fingerprints[label].append(digest_file)
            first = seen_hashes.setdefault(digest_file, source)
            if first != source:
                duplicate_content.append(dict(first=first, other=source, role=label))
            selected_by_size[path.stat().st_size].add(digest_file)
        print(f'{label}: {len(payload["images"])} files read', flush=True)
    for role, images in exclusions.items():
        for source, path in images:
            possible = selected_by_size.get(path.stat().st_size)
            if possible and (digest_file := file_sha256(path)) in possible:
                duplicate_content.append(dict(first=seen_hashes[digest_file], other=source, role=role))
        print(f'{role}: {len(images)} candidate exclusions checked', flush=True)
    if duplicate_content:
        write_json(output / 'overlap.json', dict(state='content_overlap', plan_sha256=digest, matches=duplicate_content))
        raise ValueError('Image content overlap violates diagnostic independence')

    receipts = {}
    for label, payload in cohorts.items():
        path = output / f'{label}.json'
        write_json(path, payload)
        receipts[label] = dict(path=str(path), sha256=file_sha256(path), images=len(payload['images']),
                               annotations=len(payload['annotations']), image_sha256=fingerprints[label])
    write_json(output / 'materialization.json', dict(state='complete', plan_sha256=digest, cohorts=receipts,
               excluded_by_role={role: len(rows) for role, rows in exclusions.items()},
               model_forwards=0, optimizer_updates=0))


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
        run(plan, args.plan_sha256, args.output)


if __name__ == '__main__':
    main()
