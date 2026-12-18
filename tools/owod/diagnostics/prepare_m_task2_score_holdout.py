"""Seal prospective M Task 2 scoring panels using only released training sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from filelock import FileLock

from tools.owod.manage_data import required_stems
from tools.owod.prepare_benchmarks import read_voc, subset
from tools.owod.diagnostics.prepare_m_task2_diagnostic_rosters import parent_sources
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def alias(name):
    return name if '_' in name else name.zfill(12)


def ordinary(ann):
    return not any(ann.get(flag) for flag in ('difficult', 'ignore', 'iscrowd')) and min(ann['bbox'][2:]) > 0


def signature(annotations, classes):
    return Counter((row['category_id'], tuple(row['voc_bbox']), row['owod_source_annotation_id'],
                    row.get('difficult', 0), row.get('iscrowd', 0), row.get('ignore', 0))
                   for row in annotations if row['category_id'] in classes)


def candidate_annotations(source, candidates, release, classes, current):
    expected = defaultdict(list)
    for row in release['annotations']:
        expected[row['image_id']].append(row)
    records, labels = {}, {}
    for name, image in candidates.items():
        raw, annotations = read_voc(source, name)
        if any(raw[key] != image[key] for key in ('id', 'owod_source_id', 'file_name', 'width', 'height')):
            raise ValueError(f'Author XML image identity changed: {name}')
        if signature(annotations, current) != signature(expected[image['id']], current):
            raise ValueError(f'Author XML Current annotations differ from the verified release: {name}')
        rows = [row for row in annotations if row['category_id'] in classes]
        records[name] = (image, rows)
        labels[name] = {row['category_id'] for row in rows if ordinary(row)}
    return records, labels


def protected_files(image_root, coco_root, protected, historical):
    identities = {alias(name) for name in historical}
    paths = {path for rows in protected.values() for _, path in rows}
    found = set()
    for directory in (image_root, coco_root / 'train2017', coco_root / 'val2017'):
        for path in directory.glob('*.jpg'):
            name = alias(path.stem)
            if name in identities:
                paths.add(path)
                found.add(name)
    by_size = defaultdict(list)
    for path in sorted(paths):
        by_size[path.stat().st_size].append(path)
    missing = identities - found - {alias(name) for name, fingerprints in historical.items() if fingerprints}
    return by_size, sorted(missing)


def select_folds(labels, classes, budget, available):
    counts = Counter(category for names in labels.values() for category in names)
    class_order = sorted(classes, key=lambda category: (counts[category], category))
    seed, size = budget['seed'], budget['images_per_fold']
    minimum = budget['ordinary_images_per_class_per_fold_minimum']
    used, folds = set(), {}
    for fold_index in range(budget['target_folds']):
        tag = f'panel-{chr(ord("a") + fold_index)}'
        order = sorted(labels, key=lambda name: hashlib.sha256(f'{seed}:{tag}:{name}'.encode()).digest())
        selected, coverage = {}, Counter()
        for category in class_order:
            for name in order:
                if coverage[category] >= minimum:
                    break
                if name in used or category not in labels[name]:
                    continue
                digest = available(name)
                if digest:
                    used.add(name)
                    selected[name] = digest
                    coverage.update(labels[name])
        for name in order:
            if len(selected) >= size:
                break
            if name not in used and (digest := available(name)):
                used.add(name)
                selected[name] = digest
                coverage.update(labels[name])
        folds[tag] = (selected, {category: coverage[category] for category in sorted(classes)})
    return folds


def run(plan, plan_sha, history, history_sha, coco_root, out):
    binding = plan['source_manifest']
    manifest = checked(**binding)
    previous, current = (set(plan['class_scope'][role]) for role in ('previous', 'current'))
    if (plan['protocol'], plan['task'], plan['formal'], manifest['protocol'], manifest['schema_version']) != (
            'm-owodb', 2, False, 'm-owodb', 3) or history['audit_sha256'] != plan['frozen_score_audit']['sha256']:
        raise ValueError('Expected the registered prospective M Task 2 roles')
    if previous != set(manifest['stages'][0]['classes']) or current != set(manifest['stages'][1]['classes']):
        raise ValueError('Previous/Current release classes changed')
    path = Path(binding['path']).resolve()
    image_root = resolve_image_root(path, manifest)
    protected = parent_sources(manifest, image_root, dict(manifest=binding, **plan['parent']))
    release_ref = plan['official_increment']
    stage = manifest['stages'][1]
    if (release_ref['sha256'] != stage['sha256']['increment_train']
            or Path(release_ref['path']).resolve() != path.parent / stage['files']['increment_train']):
        raise ValueError('Changed release binding')
    release = checked(release_ref['path'], release_ref['sha256'])
    images = {row['owod_source_id']: row for row in release['images']}
    if set(images) != set(manifest['splits']['t2_train']):
        raise ValueError('M Task 2 increment source IDs differ from the verified release')
    historical = history['sources_and_fingerprints']
    excluded = {alias(name) for name in historical}
    excluded.update(alias(name) for rows in protected.values() for name, _ in rows)
    candidates = {name: images[name] for name in sorted(images) if alias(name) not in excluded}
    budget = plan['cpu_budget']
    if len(candidates) > budget['max_candidate_metadata_images']:
        raise ValueError('Candidate metadata exceeds the preregistered source budget')

    classes = previous | current
    print(f'Reconciling Current annotations for {len(candidates)} official increment candidates', flush=True)
    records, labels = candidate_annotations(image_root.parent, candidates, release, classes, current)
    supply = Counter(category for row in labels.values() for category in row)
    receipt = dict(formal=False, model_forwards=0, optimizer_updates=0, candidates=len(candidates),
                   plan_sha256=plan_sha, historical_role_input_sha256=history_sha,
                   ordinary_candidate_images_by_class={category: supply[category] for category in sorted(classes)})
    minimum = budget['ordinary_images_per_class_per_fold_minimum']
    too_few = {category: supply[category] for category in sorted(classes)
               if supply[category] < minimum * budget['target_folds']}
    if too_few:
        return dict(receipt, state='blocked', reason='insufficient_released_class_support', insufficient_classes=too_few)

    digest = hashlib.sha256()
    for name in required_stems('m-owodb'):
        digest.update(name.encode())
        digest.update((image_root.parent / 'Annotations' / (name + '.xml')).read_bytes())
    xml_sha = digest.hexdigest()
    if xml_sha != manifest['source_hashes']['author_xml_collection_sha256']:
        raise ValueError('The raw author XML collection differs from the schema-3 manifest')

    by_size, missing = protected_files(image_root, coco_root, protected, historical)
    if missing:
        return dict(receipt, state='blocked', reason='historical_image_content_unresolved', missing_historical_sources=missing)
    protected_hashes = {digest for hashes in historical.values() for digest in hashes}
    selected_hashes = set()
    byte_hashes = {}
    print(f'Checking candidate image content against {sum(map(len, by_size.values()))} protected files', flush=True)

    def available(name):
        file = image_root / candidates[name]['file_name']
        if name not in byte_hashes:
            size = file.stat().st_size
            protected_hashes.update(file_sha256(path) for path in by_size.pop(size, []))
            byte_hashes[name] = file_sha256(file)
        digest = byte_hashes[name]
        if digest in protected_hashes or digest in selected_hashes:
            return None
        selected_hashes.add(digest)
        return digest

    folds = select_folds(labels, classes, budget, available)
    coverage = {tag: dict(images=len(names), ordinary_images_by_class=counts)
                for tag, (names, counts) in folds.items()}
    if any(row['images'] != budget['images_per_fold']
           or min(row['ordinary_images_by_class'].values()) < minimum for row in coverage.values()):
        return dict(receipt, state='blocked', reason='could_not_fill_content_disjoint_panels', folds=coverage)
    for tag, (names, _) in folds.items():
        output = out / f'{tag}.json'
        content = subset(sorted(names), classes, records)
        content['categories'] = [row for row in content['categories'] if row['id'] in classes]
        write_json(output, content)
        coverage[tag].update(path=str(output), sha256=file_sha256(output), sources_and_fingerprints=names)
    return dict(receipt, state='complete', author_xml_collection_sha256=xml_sha, folds=coverage,
                quarantine_required_in=('increment', 'balanced_finetune'))


def audit_fit_quarantine(plan, plan_sha):
    binding = plan['source_manifest']
    manifest = checked(**binding)
    locked = checked(**plan['parent_lock'])
    sealed = checked(**plan['sealed_holdout'])
    if ((plan['protocol'], plan['task'], plan['formal'], manifest['schema_version'], manifest['protocol'])
            != ('m-owodb', 2, False, 3, 'm-owodb') or locked['state'] != 'locked'
            or locked['official_protocol_manifest']['sha256'] != binding['sha256']
            or sealed['state'] != 'complete' or sealed['plan_sha256'] != plan['holdout_plan_sha256']
            or set(plan['fit_inputs']) != {'increment', 'balanced_finetune'}):
        raise ValueError('Expected the sealed Task 2 holdout and locked formal Task 1 parent')
    manifest_path = Path(binding['path']).resolve()
    image_root = resolve_image_root(manifest_path, manifest)
    official = set(manifest['splits']['t2_train'])
    labels = set(manifest['stages'][1]['active_classes'])
    panel_aliases, panel_fingerprints, panel_sizes, folds = set(), set(), set(), {}
    for fold, panel in sealed['folds'].items():
        payload = checked(panel['path'], panel['sha256'])
        source_rows = {row['owod_source_id']: row['file_name'] for row in payload['images']}
        if (len(source_rows) != panel['images'] or set(source_rows) != set(panel['sources_and_fingerprints'])
                or not set(source_rows) <= official or {row['category_id'] for row in payload['annotations']} != labels):
            raise ValueError(f'Changed released holdout annotations or identities on {fold}')
        for source, path in source_rows.items():
            image = image_root / path
            digest = file_sha256(image)
            source_alias = alias(source)
            if digest != panel['sources_and_fingerprints'][source] or source_alias in panel_aliases or digest in panel_fingerprints:
                raise ValueError(f'Changed or repeated held-out source: {source}')
            panel_aliases.add(source_alias)
            panel_fingerprints.add(digest)
            panel_sizes.add(image.stat().st_size)
        folds[fold] = dict(images=len(source_rows), classes=len(labels),
                           minimum_ordinary_images=min(panel['ordinary_images_by_class'].values()))
    reports = {}
    for phase, reference in plan['fit_inputs'].items():
        payload = checked(reference['path'], reference['sha256'])
        if len(payload['images']) != reference['images']:
            raise ValueError(f'Changed fit image count for {phase}')
        if phase == 'balanced_finetune' and reference['sha256'] != manifest['stages'][1]['sha256']['train']:
            raise ValueError('Use the author balanced-memory annotations')
        source_overlap, byte_overlap = [], []
        for row in payload['images']:
            name = row['owod_source_id']
            image = image_root / row['file_name']
            if alias(name) in panel_aliases:
                source_overlap.append(name)
            if image.stat().st_size in panel_sizes and file_sha256(image) in panel_fingerprints:
                byte_overlap.append(name)
        reports[phase] = dict(images=len(payload['images']), source_overlap=source_overlap, byte_overlap=byte_overlap)
        print(f'Finished quarantine {phase}', flush=True)
    passed = all(not row['source_overlap'] and not row['byte_overlap'] for row in reports.values())
    return dict(state='complete' if passed else 'blocked', formal=False, plan_sha256=plan_sha,
                holdout_sha256=plan['sealed_holdout']['sha256'], folds=folds, fit=reports,
                passed=passed, optimizer_updates=0, model_forwards=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--history-sha256', required=True)
    parser.add_argument('--coco-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    history = checked(args.history, args.history_sha256)
    args.output.mkdir(parents=True, exist_ok=True)
    quarantine = plan.get('scope') == 'fit_quarantine_only'
    result = args.output / ('fit-quarantine.json' if quarantine else 'materialization.json')
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if result.exists():
            raise FileExistsError(result)
        if quarantine:
            receipt = audit_fit_quarantine(plan, args.plan_sha256)
        else:
            receipt = run(plan, args.plan_sha256, history, args.history_sha256, args.coco_root, args.output)
        write_json(result, receipt)
        print(f'{receipt["state"]}: {result}', flush=True)


if __name__ == '__main__':
    main()
