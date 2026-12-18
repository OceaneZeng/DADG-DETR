"""Seal the two training-only OWOD protocols together, without opening author evaluation files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.owod.benchmark_spec import split_digest
from tools.owod.protocol import _validate_payload, file_sha256, read_json
from tools.owod.screening_data import merge_training, select_images, source_ids, subset

MANIFESTS = {'m-owodb': 'a5bd4b44dbded3f7f5e62bc3e95e2f69ac9f3eedcead3b3daeb64c32a59daa94',
             's-owodb': '0060c5f7b080ea417f88295fdcabd7308cc745610319a160ce9787e219d87640'}
PARENT = '73af0cbce3bd052d9a11cab92097c4a7d96bfab3a99179aa901b48904525ab1f'
SCREEN = '60e40e95d47a476507a425d2c9897b0fc0acd1f8f6829258fc5a850072fcd31b'
DINO = '156f8c4166a23dc2951ae811e39d76a06269c565932edf647c0187e65cd7aa7c'
FIXED = {
    'fit': ('task1-fit.json', '2e0253c96649ae0e5ab20f865e6c1d32187c2240319e4c6b36b916e8873ff572', 14896),
    'known': ('task1-holdout.json', '7cd183fb9cc1b756a1c7c7c41cf7974361885cb7084fe40cb3226f933d7f0ce8', 1655),
    'proxy': ('holdout1024.json', 'aa41ca60413cb3a7fa730d7152523551a78bc65f3dd9d3965a1083e62ed486cc', 1024),
    'reference': ('reference128.json', 'cc1a2c6df3dafce388b1cc8c1113e3bf23f3f30ad257f8b183320c8762883933', 128),
}
SCOPE = dict(formal=False, paper_comparable=False, author_test_evaluations=0)
KIND = 'training_panels_10plus3_v1'


def verified(path, digest):
    path = Path(path)
    if not path.is_file() or file_sha256(path) != digest:
        raise ValueError(f'Changed or missing sealed input: {path}')
    return path


def verify_parent(path, checkpoint):
    """The single cross-plan transition is the immutable M Task 1 endpoint."""
    verified(path, PARENT)
    saved = checkpoint['args']
    if (checkpoint['epoch'] != 9 or saved.epochs != 10 or saved.owod_stage != 0
            or saved.owod_phase != 'increment' or saved.owod_protocol != 'm-owodb'
            or saved.owod_screening_sha256 != SCREEN or saved.backbone_weights_sha256 != DINO
            or not saved.screen_within_class_rank or saved.batch_size != 2
            or getattr(saved, 'world_size', 1) != 1 or saved.seed != 42):
        raise ValueError('Invalid archived G1-6-11 Task 1 parent')
    state = checkpoint['optimizer']['state']
    steps = {int(item['step']) for item in state.values() if 'step' in item}
    if steps != {74480}:
        raise ValueError('Invalid G1-6-11 optimizer steps')


def source_manifest(path):
    """Only the approved schema-3 training roles are addressable here."""
    path = Path(path)
    protocol = path.parent.name
    verified(path, MANIFESTS[protocol])
    doc = read_json(path)
    if doc['schema_version'] != 3 or doc['protocol'] != protocol or not doc['official_annotations']:
        raise ValueError('Expected the pinned schema-3 training sources')
    result = {k: doc[k] for k in ('protocol', 'image_root', 'category_order_source_ids')}
    # Do not forward the original evaluation roster or its annotation paths.
    result.update(**SCOPE, validation_mode=KIND, stages=[],
                  evaluation={k: doc['evaluation'][k] for k in
                              ('protocol', 'task_class_ids', 'ap_mode', 'wi_recall', 'iou_threshold')})
    for i, record in enumerate(doc['stages']):
        current = {k: record[k] for k in ('classes', 'active_classes', 'unknown_classes')}
        current['sources'] = {}
        for key in (('increment_train', 'train') if i else ('increment_train',)):
            role = f't{i+1}_' + ('train' if key == 'increment_train' else 'ft')
            ids = doc['splits'][role]
            if split_digest(ids) != doc['split_hashes'][role]:
                raise ValueError(f'Changed training roster {role}')
            current['sources'][key] = (path.parent / record['files'][key], record['sha256'][key], ids)
        result['stages'].append(current)
    return result


def training_source(doc, stage, key):
    record = doc['stages'][stage]
    path, digest, ids = record['sources'][key]
    payload = read_json(verified(path, digest))
    classes = record['classes' if key == 'increment_train' else 'active_classes']
    _validate_payload(payload, set(classes), ids, f"{doc['protocol']} stage {stage} {key}")
    return payload


def identity_groups(inventories):
    """Unify shared source IDs and byte aliases, including transitive cross-protocol aliases."""
    parents = {}
    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    seen = {}
    for inventory in inventories.values():
        for name, digest in inventory.items():
            if not isinstance(digest, str) or len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
                raise ValueError(f'Missing training image digest for {name}')
            parents.setdefault(name, name)
            other = seen.setdefault(digest, name)
            first, second = sorted((root(name), root(other)))
            parents[second] = first
    return {name: root(name) for name in parents}


def separate(training, held, groups, label):
    overlap = {groups[n] for n in training} & {groups[n] for n in held}
    if overlap:
        raise ValueError(f'{label}: {len(overlap)} leaking image groups')


def filtered(payload, classes, groups, held):
    blocked = {groups[n] for n in held}
    names = source_ids(payload)
    removed = {n for n in names if groups[n] in blocked}
    result = subset(payload, names - removed, classes)
    separate(source_ids(result), held, groups, 'derived training set')
    _validate_payload(result, set(classes), sorted(names - removed), 'derived training set')
    return result, sorted(removed)


def draw(payload, count, classes, seed, blocked, groups):
    # An unambiguous representative per identity group, stable under input reordering.
    eligible = {im['id']: im['owod_source_id'] for im in payload['images']}
    ordinary = {eligible[a['image_id']] for a in payload['annotations']
                if not any(a.get(k) for k in ('ignore', 'iscrowd', 'difficult'))}
    pool = {}
    for name in sorted(ordinary):
        key = groups[name]
        if key not in blocked:
            pool.setdefault(key, name)
    names = select_images(payload, count, classes, seed, excluded=source_ids(payload) - set(pool.values()))
    if len({groups[n] for n in names}) != count:
        raise ValueError('Repeated panel identity')
    return names


def write_once(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = data if isinstance(data, bytes) else json.dumps(data, sort_keys=True, separators=(',', ':'),
                                                          allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if not path.exists():
        tmp = path.with_suffix('.pending')
        with tmp.open('xb') as f:
            f.write(raw)
        try:
            if os.name == 'nt':
                tmp.rename(path)  # On Windows rename refuses an existing destination.
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    verified(path, digest)
    return digest


def choose_panels(docs, legacy, groups):
    fixed = {key: source_ids(value) for key, value in legacy.items()}
    if fixed['fit'] | fixed['known'] != set(docs['m-owodb']['stages'][0]['sources']['increment_train'][2]):
        raise ValueError('Task 1 parent does not match the training roster')
    held = set()
    for key in ('known', 'proxy', 'reference'):
        separate(fixed[key], held | fixed['fit'], groups, key)
        held.update(fixed[key])
    memory = set().union(*(set(row['sources']['train'][2])
                           for doc in docs.values() for row in doc['stages'][1:]))
    blocked = {groups[n] for n in fixed['fit'] | held | memory}
    panels = {}
    for tag, doc in docs.items():
        known = set()
        for stage, record in enumerate(doc['stages']):
            if tag == 'm-owodb' and stage == 0:
                known.update(fixed['known'])
                panels[tag, stage] = {k: fixed[k] for k in ('known', 'proxy', 'reference')}
                continue
            payload = training_source(doc, stage, 'increment_train')
            count = min(FIXED['known'][2], max(len(record['classes']), len(payload['images']) // 10))
            names = draw(payload, count, record['classes'], f'42:{tag}:{stage}:known', blocked, groups)
            blocked.update(groups[n] for n in names)
            held.update(names)
            known.update(names)
            panels[tag, stage] = {'known': set(known)}
            del payload
    for tag, doc in docs.items():
        for stage in range(3):
            if 'proxy' in panels[tag, stage]:
                continue
            # Use only images from unreleased tasks, and only for evaluation.
            seen = {groups[n] for r in doc['stages'][:stage+1] for n in r['sources']['increment_train'][2]}
            future = merge_training([training_source(doc, i, 'increment_train') for i in range(stage+1, 4)])
            names = draw(future, 1024, doc['stages'][stage]['unknown_classes'],
                         f'42:{tag}:{stage}:proxy', blocked | seen, groups)
            blocked.update(groups[n] for n in names)
            held.update(names)
            panels[tag, stage]['proxy'] = names
            del future
    separate(held - fixed['known'] - fixed['proxy'] - fixed['reference'], memory, groups, 'new panels / memory')
    separate(held, fixed['fit'], groups, 'all panels / parent')
    return panels, held


def seal(args):
    docs = {tag: source_manifest(args.data / tag / 'split_manifest.json') for tag in MANIFESTS}
    inventories, hashes = {}, {}
    for protocol, doc in docs.items():
        path = args.inventory / f'{protocol[0]}-remote-sha256.json'
        roster = set().union(*(set(rec[2]) for r in doc['stages'] for rec in r['sources'].values()))
        values = read_json(path)
        if set(values) != roster:
            raise ValueError(f'Incomplete training-only inventory for {protocol}')
        inventories[protocol] = values
        hashes[protocol] = file_sha256(path)
    groups = identity_groups(inventories)
    old_paths, legacy = {}, {}
    for role, (name, digest, count) in FIXED.items():
        path = (args.known_root if role in ('fit', 'known') else args.proxy_root) / name
        old_paths[role] = verified(path, digest)
        legacy[role] = read_json(path)
        if len(source_ids(legacy[role])) != count:
            raise ValueError(f'Wrong fixed panel size: {role}')
    panels, held = choose_panels(docs, legacy, groups)
    spec = dict(**SCOPE, kind=KIND, seed=42, manifest_sha256=MANIFESTS, inventory_sha256=hashes,
                parent_sha256=PARENT, parent_screen_sha256=SCREEN, protocols={},
                isolation=dict(held_id_count=len(held), held_group_count=len({groups[s] for s in held}),
                               known_policy='Cumulative released classes. Up to 1655 images or 10% per increment. M T1 fixed.',
                               proxy_policy='1024 future-only images per T1-3. Fixed M T1 panels retained.',
                               memory_policy='Remove all fixed panel collisions without replacement. New draws avoid all FT lists.'))
    for protocol, doc in docs.items():
        print(f'Preparing {protocol}', flush=True)
        stages = spec['protocols'][protocol] = []
        for stage, record in enumerate(doc['stages']):
            fixed = protocol == 'm-owodb' and stage == 0
            entry = dict(files={}, removed={}, sizes={})
            stages.append(entry)
            def save(role, payload, original=None):
                path = args.output / protocol / f'stage_{stage}' / (role + '.json')
                digest = write_once(path, original.read_bytes() if original else payload)
                entry['files'][role] = dict(path=path.relative_to(args.output).as_posix(), sha256=digest)
                entry['sizes'][role] = len(payload['images'])
            for key in record['sources']:
                src = training_source(doc, stage, key)
                allowed = record['classes' if key == 'increment_train' else 'active_classes']
                fit, removed = filtered(src, allowed, groups, held)
                if fixed and (source_ids(fit) != source_ids(legacy['fit']) or fit != legacy['fit']):
                    raise ValueError('The fixed M Task 1 fit would change')
                entry['removed'][key] = removed
                save(key, fit, old_paths['fit'] if fixed else None)
                del fit, src
            if not stage:
                entry['files']['train'] = entry['files']['increment_train']
                entry['sizes']['train'] = entry['sizes']['increment_train']
            for role, ids in panels[protocol, stage].items():
                if fixed:
                    save(role, legacy[role], old_paths[role])
                    continue
                known = role == 'known'
                indices = range(stage+1) if known else range(stage+1, 4)
                classes = record['active_classes' if known else 'unknown_classes']
                val = merge_training([subset(training_source(doc, j, 'increment_train'), ids, classes)
                                      for j in indices])
                _validate_payload(val, set(classes), sorted(ids), f'{protocol}.{stage}.{role}')
                save(role, val)
            print(stage, entry['sizes'], {k: len(v) for k, v in entry['removed'].items()}, flush=True)
    audit_export(args.output, spec, groups, inventories)
    digest = write_once(args.output / 'seal.json', spec)
    print('Zero training/evaluation overlap verified. Seal SHA-256', digest, flush=True)
    return spec


def audit_export(root, spec, groups, inventories):
    """Read exported artifacts back independently and check every training consumer."""
    train, held = set(), set()
    for tag, stages in spec['protocols'].items():
        for stage, entry in enumerate(stages):
            for key, loc in entry['files'].items():
                payload = read_json(verified(root / loc['path'], loc['sha256']))
                names = source_ids(payload)
                if len(names) != entry['sizes'][key] or not names <= inventories[tag].keys():
                    raise ValueError('Exported panel membership changed')
                (train if key in ('train', 'increment_train') else held).update(names)
    separate(train, held, groups, 'cross-protocol global audit')
    for inventory in inventories.values():
        if {inventory[k] for k in train if k in inventory} & {inventory[k] for k in held if k in inventory}:
            raise ValueError('Exported panels overlap training bytes')
    spec['isolation'].update(training_ids=len(train), held_ids=len(held), identity_overlap=0,
                             sha256_overlap=0, memory_overlap=0, calibration_overlap=0)


def panel_files(manifest_path, token, stage):
    path, digest = token
    spec = read_json(verified(path, digest))
    doc = source_manifest(Path(manifest_path))
    if (spec.get('kind') != KIND or spec['manifest_sha256'] != MANIFESTS or spec['parent_sha256'] != PARENT
            or any(spec.get(key) != value for key, value in SCOPE.items())
            or any(spec['isolation'][k] != 0 for k in ('identity_overlap', 'sha256_overlap',
                                                       'memory_overlap', 'calibration_overlap'))):
        raise ValueError('Unverified training-source evaluation seal')
    entry = spec['protocols'][doc['protocol']][stage]
    files = {key: verified(Path(path).parent / meta['path'], meta['sha256']) for key, meta in entry['files'].items()}
    if ('proxy' in files) != (stage < 3) or (stage < 3 and entry['sizes']['proxy'] != 1024):
        raise ValueError('Missing or unexpected future-source panel')
    doc['evaluation'].update(known_only_screening=True, test_split='training_source_known',
                             image_source_ids=[x['owod_source_id'] for x in read_json(files['known'])['images']],
                             duplicate_test_entries=0)
    return doc, files


def calibration_record(run, plan_path, args):
    stage = run['stage']
    directory = Path(run['output_dir'])
    source = Path(run['command'][run['command'].index('--checkpoint') + 1])
    doc, files = panel_files(args.manifest, args.training_panels, stage)
    receipt = read_json(directory / 'calibration_complete.json')
    path = directory / f'gnn_stage{stage}.pt'
    if not receipt.get('production_ready') or Path(receipt['gnn_checkpoint']) != path:
        raise ValueError('Incomplete panel calibration')
    return dict(**SCOPE, stage=stage, protocol=doc['protocol'], plan_sha256=file_sha256(plan_path),
                panel_sha256=args.training_panels[1], source_sha256=file_sha256(source),
                train_sha256=file_sha256(files['train']), gnn_sha256=file_sha256(path),
                completion_sha256=file_sha256(directory / 'calibration_complete.json'))


def verify_task2_reference(plan, args):
    """Validate the original 1x2 plan and its separately calibrated stage 0 before branching."""
    branch = plan['task2_comparison']
    path = verified(branch['reference_plan'], branch['reference_sha256'])
    original = read_json(path)
    if (path.parent == args.output_dir / 'm-owodb' / 'seed_42'
            or original['protocol'] != 'm-owodb' or original.get('task2_comparison')
            or original['panel_parent_sha256'] != PARENT
            or any(original.get(k) != v for k, v in SCOPE.items())
            or any(original[k] != plan[k] for k in ('manifest_sha256', 'panel_sha256',
                       'backbone_weights_sha256', 'panel_layout', 'task1_reused', 'full_10plus3'))
            or [(r['stage'], r['phase'], r['epochs']) for r in plan['runs']]
            != [(1, 'increment', 10), (1, 'finetune', 3)]):
        raise ValueError('M Task 2 comparison needs the matching original panel plan and a fresh directory')
    source = verified(path.parent / 'benchmark_plan.json', original['prepared_panel_plan_sha256'])
    calibration = original['runs'][0]
    gnn = Path(branch['reused_stage0_gnn'])
    if (calibration != read_json(source)['runs'][0] or calibration['phase'] != 'calibration'
            or calibration['stage'] != 0 or gnn != Path(calibration['output_dir']) / 'gnn_stage0.pt'):
        raise ValueError('Different stage 0 calibration source')
    receipt = read_json(gnn.parent / 'panel_calibration.json')
    if receipt != calibration_record(calibration, source, args) or receipt['source_sha256'] != PARENT:
        raise ValueError('Stage 0 GNN or its calibration inputs changed')
    branch['gnn_sha256'] = receipt['gnn_sha256']


def verify_prepared_calibration(path, expected, single, args):
    """Bind a completed, pre-training M calibration to its original two-rank plan."""
    original = read_json(verified(path, args.prepared_panel_plan_sha256))
    first = single['runs'][0]
    if (original != expected or original['runs'][0] != first
            or first.get('kind') != 'calibration' or first['stage'] != 0
            or original['protocol'] != 'm-owodb' or original['panel_parent_sha256'] != PARENT
            or original['panel_sha256'] != args.training_panels[1]
            or single['prepared_panel_plan_sha256'] != args.prepared_panel_plan_sha256):
        raise ValueError('Prepared M calibration has a different source or schedule')
    if not (path.parent / 'benchmark_plan_1x2.json').exists():
        if any(p.name not in ('gnn', path.name) for p in path.parent.iterdir()):
            raise ValueError('Cannot change the GPU layout after training has started')
    receipt = read_json(Path(first['output_dir']) / 'panel_calibration.json')
    if receipt != calibration_record(first, path, args):
        raise ValueError('Prepared calibration receipt or GNN changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data', 'inventory', 'known-root', 'proxy-root', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    seal(parser.parse_args())


if __name__ == '__main__':
    main()
