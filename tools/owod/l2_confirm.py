"""Seal and load the paired L2-Confirm Task 2 data. No image or test file access."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from tools.owod.benchmark_spec import load_manifest, manifest_path, split_digest
from tools.owod.protocol import _validate_payload, read_json
from tools.owod.screening_data import select_images, source_ids, subset
from tools.owod.training_panels import (KIND, MANIFESTS, SCOPE, identity_groups, separate,
                                        source_manifest, verified, write_once)

PANEL_SHA256 = '853393c45fdefb78c9e280d097a2ecbd9b44f5ec760218d1b285f696d1f2c599'
V2_SHA256 = '467abf3e84d655490f4a8469bcfcbfa6eab5e064aac539f1cedbdf32ba79d19b'
SEED, MIN_IMAGES = 42, 30
BUDGET = {'known': 1500, 'increment_train': 8000}


def confirm_files(args, stage):
    """Resolve only the sealed training roles and released-class holdout, never the proxy."""
    panel, panel_sha = args.training_panels
    seal, seal_sha = args.l2_confirm_seal
    if panel_sha != PANEL_SHA256 or seal_sha != V2_SHA256 or stage not in (0, 1):
        raise ValueError('Expected the pinned L2-Confirm v2 and parent training-panel seals')
    parent = parent_seal(panel)
    report = read_json(verified(seal, seal_sha))
    doc = source_manifest(Path(args.owod_manifest))
    tag = doc['protocol']
    entry = parent['protocols'][tag][stage]
    panel_root = Path(panel).resolve().parent
    if stage == 0:
        # Instance transfer still draws its bank from the original Task 1 parent.
        meta = entry['files']['increment_train']
        return doc, {'increment_train': verified(panel_root / meta['path'], meta['sha256'])}

    ref = report['protocols'][tag]
    path = verified(Path(seal).resolve().parent / ref['path'], ref['sha256'])
    spec = read_json(path)
    common = dict(**SCOPE, kind='l2_confirm_task2', version=2, seed=SEED, stage=1,
                  parent_panel_sha256=panel_sha)
    sizes = dict(BUDGET, train=entry['sizes']['train'])
    if (any(data.get(k) != v for data in (report, spec) for k, v in common.items())
            or spec['protocol'] != tag or spec['parent_manifest_sha256'] != MANIFESTS[tag]
            or spec['parent_files'] != {k: entry['files'][k] for k in sizes}
            or spec['sizes'] != sizes or ref['sizes'] != sizes
            or spec['sha256']['train'] != entry['files']['train']['sha256']):
        raise ValueError('L2-Confirm subset differs from the sealed protocol or memory')

    record = doc['stages'][stage]
    files, seen = {}, set()
    for role, count in sizes.items():
        meta = entry['files'][role]
        source = verified(panel_root / meta['path'], meta['sha256'])
        files[role] = verified(path.parent / spec['files'][role], spec['sha256'][role])
        payload = read_json(files[role])
        order = [im['owod_source_id'] for im in payload['images']]
        ids = set(order)
        classes = record['classes' if role == 'increment_train' else 'active_classes']
        _validate_payload(payload, set(classes), order, f'{tag}/{role}')
        if (len(ids) != count or split_digest(order) != spec['source_order_sha256'][role]
                or ids & seen):
            raise ValueError(f'Invalid L2-Confirm membership or order for {role}')
        seen.update(ids)
        if role == 'known':
            if sorted(ids) != spec['heldout_source_ids'] or not ids <= source_ids(read_json(source)):
                raise ValueError('L2-Confirm validation outside the sealed known panel')
            doc['evaluation'].update(known_only_screening=True, test_split='training_source_known',
                                     image_source_ids=order, duplicate_test_entries=0)
        elif not ids <= (set(record['sources'][role][2]) - set(entry['removed'][role])):
            raise ValueError(f'L2-Confirm {role} outside the sealed training panel')
    doc['l2_confirm_subset_sha256'] = ref['sha256']
    return doc, files


def ordinary(ann):
    return not any(ann.get(key) for key in ('difficult', 'ignore', 'iscrowd'))


def coverage(payload, classes, eligible):
    """Count boxes and distinct positive images separately, in protocol order."""
    names = {x['id']: x['owod_source_id'] for x in payload['images']}
    categories = {x['id']: x['name'] for x in payload['categories']}
    images, gt, total = defaultdict(set), Counter(), Counter()
    for ann in payload['annotations']:
        name, category = names[ann['image_id']], ann['category_id']
        if name in eligible:
            total[category] += 1
            if ordinary(ann):
                images[category].add(name)
                gt[category] += 1
    return [dict(category_id=c, name=categories[c], images=len(images[c]), gt=gt[c],
                 annotations=total[c], image_shortfall=max(0, MIN_IMAGES - len(images[c])))
            for c in classes]


def parent_seal(seal):
    spec = read_json(verified(seal, PANEL_SHA256))
    if (spec['kind'] != KIND or spec['manifest_sha256'] != MANIFESTS or spec['seed'] != SEED
            or any(spec[k] != v for k, v in SCOPE.items())
            or any(spec['isolation'][k] for k in ('identity_overlap', 'sha256_overlap',
                                                  'calibration_overlap', 'memory_overlap'))):
        raise ValueError('Expected the verified training-only panel seal')
    return spec


def inputs(seal):
    spec = parent_seal(seal)
    inventories, panels = {}, {}
    tests, memory, held = set(), set(), set()
    for tag in MANIFESTS:
        # Only embedded exclusion IDs. Never resolve the external evaluation paths.
        stage = source_manifest(manifest_path(tag))['stages'][1]
        manifest = load_manifest(tag)
        tests.update(manifest['splits'][manifest['evaluation']['test_split']])
        memory.update(manifest['splits']['t2_ft'])
        inventory = seal.parent.parent / f'{tag[0]}-remote-sha256.json'
        inventories[tag] = read_json(verified(inventory, spec['inventory_sha256'][tag]))
        # The seal lists the removed identities, including byte aliases. No proxy GT needed.
        for row in spec['protocols'][tag]:
            held.update(row['removed']['increment_train'])
        entry = spec['protocols'][tag][1]
        panels[tag] = {}
        for role in (*BUDGET, 'train'):
            meta = entry['files'][role]
            path = verified(seal.parent / meta['path'], meta['sha256'])
            data = read_json(path)
            ids = source_ids(data)
            classes = stage['classes' if role == 'increment_train' else 'active_classes']
            expected = (ids if role == 'known' else
                        set(stage['sources'][role][2]) - set(entry['removed'][role]))
            _validate_payload(data, set(classes), sorted(expected), f'{tag}/{role}')
            if len(ids) != entry['sizes'][role] or not ids <= inventories[tag].keys():
                raise ValueError(f'Invalid panel membership for {tag}/{role}')
            panels[tag][role] = (path, data, classes)
    groups = identity_groups(inventories)
    if len({groups[x] for x in held}) != spec['isolation']['held_group_count']:
        raise ValueError('Incomplete held-out identities')
    if tests & groups.keys():
        raise ValueError('Training source overlaps an embedded author test identity')
    return spec, panels, groups, held, memory, tests


def pool(data, groups, excluded):
    by_id = {im['id']: im['owod_source_id'] for im in data['images']}
    positives = {by_id[a['image_id']] for a in data['annotations'] if ordinary(a)}
    representatives = {}
    for name in sorted(positives):
        key = groups[name]
        if key not in excluded:
            representatives.setdefault(key, name)
    return representatives


def build(seal: Path, output: Path):
    spec, panels, groups, held, memory, tests = inputs(seal)
    held_groups = {groups[x] for x in held}
    memory_groups = {groups[x] for x in memory}
    pools = {tag: pool(files['increment_train'][1], groups, held_groups | memory_groups)
             for tag, files in panels.items()}
    # Assign a shared image once, without looking at its category in the other protocol.
    shared = set.intersection(*(set(p) for p in pools.values()))
    for key in shared:
        owner = hashlib.sha256(f'{SEED}:protocol:{key}'.encode()).digest()[0] % 2
        del pools[('m-owodb', 's-owodb')[1 - owner]][key]

    report = dict(**SCOPE, kind='l2_confirm_task2', version=2, seed=SEED, stage=1,
                  parent_panel_sha256=PANEL_SHA256, inventory_sha256=spec['inventory_sha256'],
                  min_per_class=MIN_IMAGES, protocols={}, shared_increment_pool=len(shared),
                  selection='Shared group assigned by SHA256(42:protocol:group) first byte parity, '
                            'even M, odd S. Cover classes then fill by SHA256(42:source_id).',
                  coverage='Distinct positive images and GT exclude difficult, ignore and crowd. '
                           'Use all available positives below 30. Memory is unchanged.',
                  unknown_metrics_available=False)
    sampled, memories = set(), {}
    for tag, files in panels.items():
        dest = output / tag
        entry = spec['protocols'][tag][1]
        record = dict(**SCOPE, kind=report['kind'], version=2, protocol=tag, stage=1, seed=SEED,
                      parent_panel_sha256=PANEL_SHA256, parent_manifest_sha256=MANIFESTS[tag],
                      parent_files={k: entry['files'][k] for k in files}, min_per_class=MIN_IMAGES,
                      files={}, sha256={}, sizes={}, source_order_sha256={}, per_class={})
        for role, (path, data, classes) in files.items():
            if role == 'train':
                eligible = chosen = source_ids(data)
                raw = path.read_bytes()
            else:
                candidates = (pool(data, groups, memory_groups) if role == 'known' else pools[tag])
                eligible = set(candidates.values())
                usable = dict(data, annotations=[a for a in data['annotations'] if ordinary(a)])
                chosen = select_images(usable, BUDGET[role], classes, SEED,
                                       source_ids(data) - eligible, min_per_class=MIN_IMAGES)
                raw = subset(data, chosen, classes)
            relative = f'stage_1/{role}.json'
            digest = write_once(dest / relative, raw)
            exported = read_json(verified(dest / relative, digest))
            _validate_payload(exported, set(classes), sorted(chosen), f'{tag}/{relative}')
            ids = source_ids(exported)
            keys = {groups[n] for n in ids}
            if len(keys) != BUDGET.get(role, entry['sizes'][role]) or len(ids) != len(keys) or ids & tests:
                raise ValueError(f'Invalid size, alias or test overlap in {tag}/{role}')
            if role == 'known':
                if not keys <= held_groups:
                    raise ValueError('Validation outside the sealed holdout')
                record['heldout_source_ids'] = sorted(ids)
            else:
                separate(ids, held, groups, f'{tag}/{role} vs global holdout')
            if role == 'train':
                if digest != entry['files'][role]['sha256']:
                    raise ValueError('Balanced memory was modified')
                memories[tag] = ids
            else:
                separate(ids, memory | sampled, groups, f'{tag}/{role} vs memory or prior sample')
                sampled.update(ids)
            rows = coverage(exported, classes, ids)
            for row, available in zip(rows, coverage(data, classes, eligible)):
                row['available_images'] = available['images']
                if row['images'] < min(MIN_IMAGES, available['images']):
                    raise ValueError(f'Unmet attainable coverage for {tag}/{role}/{row["name"]}')
            record['per_class'][role] = rows
            record['files'][role] = relative
            record['sha256'][role] = digest
            record['sizes'][role] = len(ids)
            record['source_order_sha256'][role] = split_digest([im['owod_source_id'] for im in exported['images']])
        digest = write_once(dest / 'subset.json', record)
        gaps = {k: {r['name']: [r['images'], r['gt']] for r in rows if r['image_shortfall']}
                for k, rows in record['per_class'].items()}
        report['protocols'][tag] = dict(path=f'{tag}/subset.json', sha256=digest,
                                       sizes=record['sizes'], below_30_images_and_gt=gaps)
        print(tag, digest, record['sizes'], 'below 30 [images, GT]', gaps, flush=True)
    report['isolation'] = dict(increment_vs_global_holdout=0, sampled_vs_t2_memory=0,
                               memory_vs_global_holdout=0, author_test_id_overlap=0,
                               cross_protocol_sample_overlap=0, held_groups=len(held_groups),
                               original_t2_memory_groups=len(memory_groups),
                               shared_fixed_memory_ids=len(set.intersection(*memories.values())))
    print('L2-Confirm SHA-256', write_once(output / 'seal.json', report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.seal, args.output)
