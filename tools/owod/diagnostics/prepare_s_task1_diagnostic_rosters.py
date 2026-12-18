"""Materialize and audit sealed S Task 1 training-source diagnostic cohorts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from filelock import FileLock

from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.screening_data import write_json


def checked(path, sha256):
    path = Path(path)
    if file_sha256(path) != sha256:
        raise ValueError(f'Input hash changed: {path}')
    return read_json(path)


def prepare(plan, digest, output):
    if plan['protocol'] != 's-owodb' or plan['task'] != 1 or plan['formal']:
        raise ValueError('Expected the sealed S Task 1 diagnostic cohorts')
    manifest = checked(**plan['inputs']['manifest'])
    release = checked(**plan['inputs']['release'])
    if manifest['schema_version'] != 3 or manifest['protocol'] != 's-owodb':
        raise ValueError('Changed author manifest')
    root = resolve_image_root(Path(plan['inputs']['manifest']['path']).resolve(), manifest)
    released = set(manifest['stages'][0]['classes'])
    images = {row['owod_source_id']: row for row in release['images']}
    if set(images) != set(manifest['splits']['t1_train']):
        raise ValueError('Author Task 1 training identities do not match the release')
    annotations = defaultdict(list)
    for row in release['annotations']:
        if row['category_id'] not in released:
            raise ValueError('Unexpected annotation outside Task 1 released classes')
        annotations[row['image_id']].append(row)

    used_sources = set(manifest['evaluation']['image_source_ids'])
    used_hashes = {}
    duplicates = []
    files = {}
    for tag, fold in plan['folds'].items():
        visible, proxy = set(fold['visible']), set(fold['masked_proxy'])
        if visible & proxy or visible | proxy != released:
            raise ValueError(f'Changed visible/proxy class partition: {tag}')
        if len(fold['fit']['source_ids']) != plan['fit_images_per_fold'] or sum(
                len(fold[role]['source_ids']) for role in ('visible_holdout', 'proxy_holdout')
        ) != plan['holdout_images_per_fold']:
            raise ValueError(f'Changed diagnostic budget: {tag}')
        for role in ('fit', 'visible_holdout', 'proxy_holdout'):
            cohort = fold[role]
            sources = cohort['source_ids']
            if len(set(sources)) != len(sources) or used_sources.intersection(sources):
                raise ValueError(f'Repeated source identity: {tag}/{role}')
            used_sources.update(sources)
            selected = [images[source] for source in sources]
            if [row['id'] for row in selected] != cohort['image_ids']:
                raise ValueError(f'Image IDs changed: {tag}/{role}')
            allowed = proxy if role == 'proxy_holdout' else visible
            held_hashes = cohort.get('image_sha256')
            rows, fingerprints = [], []
            for offset, image in enumerate(selected):
                source = image['owod_source_id']
                digest_image = file_sha256(root / image['file_name'])
                fingerprints.append(digest_image)
                if held_hashes is not None and digest_image != held_hashes[offset]:
                    raise ValueError(f'Holdout image bytes changed: {source}')
                old_source = used_hashes.setdefault(digest_image, source)
                if old_source != source:
                    duplicates.append([old_source, source])
                image_rows = annotations[image['id']]
                filtered = [a for a in image_rows if a['category_id'] in allowed]
                if not filtered or (role != 'fit' and len(filtered) != len(image_rows)):
                    raise ValueError(f'Invalid image annotation role: {tag}/{role}/{source}')
                rows.extend(filtered)
                if (offset + 1) % 2048 == 0:
                    print(f'{tag}/{role}: {offset + 1}/{len(selected)} source files checked', flush=True)
            files[tag, role] = (selected, sorted(rows, key=lambda a: a['id']), fingerprints, allowed)
    if duplicates:
        write_json(output / 'overlap.json', dict(state='image_content_overlap', plan_sha256=digest, pairs=duplicates))
        raise ValueError('Identical image content occurs across diagnostic source identities')

    summary = {}
    for (tag, role), (selected, rows, fingerprints, allowed) in files.items():
        destination = output / f'{tag}-{role}.json'
        categories = [c for c in release['categories'] if c['id'] in allowed]
        write_json(destination, dict(release, images=selected, annotations=rows, categories=categories))
        summary[f'{tag}/{role}'] = dict(path=str(destination), sha256=file_sha256(destination),
                                     images=len(selected), annotations=len(rows), image_sha256=fingerprints)
    write_json(output / 'materialization.json', dict(state='complete', plan_sha256=digest, folds=summary,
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
        prepare(plan, args.plan_sha256, args.output)


if __name__ == '__main__':
    main()
