"""Seal the two S Task 1 mixed-source ranking panels without scoring them."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from tools.analysis.s_task1_dense_capacity import SIZES, exclusion_fingerprint
from tools.analysis.s_task1_mixed_ranking_capacity import provenance_inputs, released_support
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def verify_panel(witness, spec, target, present, ordinary, selected, eligible, allow_mixed_visible):
    visible, proxy = set(spec['visible']), set(spec['masked_proxy'])
    visible_sources = witness['visible_sources']
    proxy_sources = {record['source_id']: record['mixed'] for record in witness['proxy_sources']}
    sources = set(visible_sources) | proxy_sources.keys()
    if (len(visible_sources) != target['visible_images_per_fold']
            or len(proxy_sources) != target['proxy_images_per_fold']
            or len(witness['proxy_sources']) != len(proxy_sources)
            or len(sources) != len(visible_sources) + len(proxy_sources)
            or selected & sources or not sources <= eligible):
        raise ValueError('The registered cross-fold identities or role budgets changed')
    mixed_visible = 0
    for source in visible_sources:
        counts = ordinary[source]
        mixed = bool(present[source] & proxy)
        if (not any(category in visible for category, _ in counts)
                or (mixed and (not allow_mixed_visible or not any(category in proxy for category, _ in counts)))):
            raise ValueError(f'Visible role changed for source {source}')
        mixed_visible += mixed
    proxy_counts = Counter()
    for source, mixed in proxy_sources.items():
        counts = ordinary[source]
        proxy_counts_for_image = {key: count for key, count in counts.items() if key[0] in proxy}
        if (not proxy_counts_for_image or (mixed != bool(present[source] & visible))
                or (mixed and not any(category in visible for category, _ in counts))):
            raise ValueError(f'Mixed or proxy role changed for source {source}')
        proxy_counts.update(proxy_counts_for_image)
    sizes = {size: sum(count for (_, bin_name), count in proxy_counts.items() if bin_name == size) for size in SIZES}
    by_class_size = {f'{category}/{size}': count for (category, size), count in proxy_counts.items()}
    if (sizes != witness['proxy_size_support'] or by_class_size != witness['proxy_class_size_support']
            or min(sizes.values()) < target['minimum_proxy_annotations_per_size_per_fold']
            or sum(proxy_sources.values()) != witness['mixed_selected']
            or mixed_visible != witness.get('mixed_visible_selected', 0)):
        raise ValueError('Registered category or size support changed')
    return sources, sizes, by_class_size


def seal(plan, output):
    inputs = plan['remote_inputs']
    capacity_plan = checked(**inputs['plan'])
    capacity = checked(**inputs['capacity'])
    if (capacity['state'], capacity['formal'], capacity['source_witness_passed'], capacity['final_seal'],
            capacity['plan_sha256']) != ('complete', False, True, False, inputs['plan']['sha256']):
        raise ValueError('Expected the pinned provisional mixed-source witness')
    pure_plan, manifest, release, roster, historical, exclusions, known_hashes, extra_history, extra_images = (
        provenance_inputs(capacity_plan))
    if extra_history != capacity['extra_history'] or set(roster['folds']) != set(capacity['folds']):
        raise ValueError('Historical exposure receipts or fold names changed')
    manifest_path = Path(pure_plan['inputs']['manifest']['path']).resolve()
    stage = manifest['stages'][0]
    test_path = (manifest_path.parent / stage['files']['full_val']).resolve()
    if (Path(inputs['author_test']['path']).resolve(), inputs['author_test']['sha256']) != (
            test_path, stage['sha256']['full_val']):
        raise ValueError('Expected the pinned author test image list')
    test_images = {row['owod_source_id']: row for row in checked(**inputs['author_test'])['images']}
    if test_images.keys() != set(manifest['evaluation']['image_source_ids']):
        raise ValueError('The author test image identities changed')

    eligible = historical - exclusions
    present, ordinary = released_support(release, eligible, set(stage['classes']))
    selected, panels = set(), {}
    allow_mixed_visible = capacity_plan.get('allow_mixed_visible_roles', False)
    for fold, spec in roster['folds'].items():
        sources, sizes, by_class_size = verify_panel(capacity['folds'][fold], spec, pure_plan['capacity_target'],
                                                   present, ordinary, selected, eligible, allow_mixed_visible)
        selected.update(sources)
        panels[fold] = sources, sizes, by_class_size
    if len(selected) != capacity['selected_sources'] or selected & test_images.keys():
        raise ValueError('The provisional witness identities changed or overlap author test')

    root = resolve_image_root(manifest_path, manifest)
    training = {row['owod_source_id']: row for row in release['images']}
    excluded_train = {source: row for source, row in training.items() if source not in eligible}
    extra = {source: row for source, row in extra_images.items() if source not in training and source not in test_images}
    fingerprints = {}
    for source in sorted(selected):
        fingerprint = file_sha256(root / training[source]['file_name'])
        if fingerprint in fingerprints or fingerprint in known_hashes:
            raise ValueError(f'Historical or within-witness content collision for source {source}')
        fingerprints[fingerprint] = source
    print(f'Verified distinct witness bytes for {len(fingerprints)} source images', flush=True)
    closure = {
        'train': exclusion_fingerprint('excluded official training', excluded_train, root, fingerprints),
        'test': exclusion_fingerprint('author test', test_images, root, fingerprints),
        'extra': exclusion_fingerprint('additional archived images', extra, root, fingerprints),
    }

    fingerprint_by_source = {source: fingerprint for fingerprint, source in fingerprints.items()}
    by_image = defaultdict(list)
    for row in release['annotations']:
        by_image[row['image_id']].append(row)
    sealed = {}
    for fold, (sources, sizes, by_class_size) in panels.items():
        images = sorted((training[source] for source in sources), key=lambda row: row['id'])
        annotations = sorted((ann for row in images for ann in by_image[row['id']]), key=lambda row: row['id'])
        source_ids = [row['owod_source_id'] for row in images]
        destination = output.parent / f'{fold}-holdout.json'
        write_json(destination, dict(release, images=images, annotations=annotations))
        mixed_visible = capacity['folds'][fold].get('mixed_visible_selected', 0)
        mixed_proxy = capacity['folds'][fold]['mixed_selected']
        sealed[fold] = dict(path=str(destination), sha256=file_sha256(destination), images=len(images),
                            annotations=len(annotations), source_ids=source_ids,
                            image_ids=[row['id'] for row in images],
                            image_sha256=[fingerprint_by_source[source] for source in source_ids],
                            proxy_size_support=sizes, proxy_class_size_support=by_class_size,
                            mixed_images=mixed_visible + mixed_proxy, mixed_visible_images=mixed_visible,
                            mixed_proxy_images=mixed_proxy)
    return dict(state='complete', formal=False, model_forwards=0, optimizer_updates=0, byte_sealed=True,
                witness_images=len(selected), folds=sealed, exclusions=closure, extra_history=extra_history)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    budget = plan['budget']
    if (plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'], budget['optimizer_updates']) != (
            's-owodb', 1, False, 0, 0):
        raise ValueError('Expected the registered CPU-only S Task 1 byte closure')
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, dict(plan_sha256=args.plan_sha256, **seal(plan, args.output)))


if __name__ == '__main__':
    main()
