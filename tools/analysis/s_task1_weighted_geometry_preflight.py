"""Audit fit-only weights and seal fresh stratified S Task 1 evaluation sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import sqrt
from pathlib import Path

from tools.analysis.s_task1_dense_capacity import ROLES, SIZES, box_size, capacity_inputs, seal_panels
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def ordinary(annotation):
    return min(annotation['bbox'][2:]) > 0 and not any(
        annotation.get(flag) for flag in ('iscrowd', 'ignore', 'difficult'))


def fit_weights(materialization, roster, excluded, ceiling):
    result = {}
    for fold, spec in roster['folds'].items():
        ref = materialization['folds'][f'{fold}/fit']
        fit = checked(ref['path'], ref['sha256'])
        if (len(fit['images']) != ref['images'] or len(fit['annotations']) != ref['annotations']
                or not {row['owod_source_id'] for row in fit['images']} <= excluded):
            raise ValueError(f'Unexpected fit identity or size for {fold}')
        visible = set(spec['visible'])
        counts = Counter(ann['category_id'] for ann in fit['annotations'] if ordinary(ann))
        if counts.keys() != visible or {row['category_id'] for row in fit['annotations']} != visible:
            raise ValueError(f'Changed visible-only fit categories: {fold}')
        least = min(counts.values())
        relative = {category: sqrt(least / count) for category, count in counts.items()}
        mean = sum(count * relative[category] for category, count in counts.items()) / sum(counts.values())
        result[fold] = dict(
            fit_sha256=ref['sha256'], ordinary_annotations=dict(counts),
            weights={category: 1 + ceiling * (relative[category] - mean) for category in sorted(counts)},
        )
    return result


def witness(pools, support, images, root, protected_hashes, plan):
    used_sources, used_hashes, taken, evidence = set(), set(protected_hashes), {}, {}
    gate = plan['stratification']
    minimum = gate['minimum_targets_per_stratum']
    for role in sorted(pools, key=lambda key: ('proxy_holdout' not in key, len(pools[key]), key)):
        proxy = role.endswith('/proxy_holdout')
        budget = gate['proxy_images_per_fold'] if proxy else gate['visible_images_per_fold']
        source_order = sorted(pools[role], key=lambda source: sha256(f'{plan["selection_seed"]}/{role}/{source}'.encode()).digest())
        selected, counts = [], Counter()
        by_stratum = defaultdict(list)
        supply = Counter()
        if proxy:
            for source in source_order:
                supply.update(support[source])
                for key in support[source]:
                    if key[0] != gate['person_category_id']:
                        by_stratum[key].append(source)

        def add(source):
            if source in used_sources or len(selected) >= budget:
                return
            fingerprint = file_sha256(root / images[source]['file_name'])
            if fingerprint not in used_hashes:
                used_sources.add(source)
                used_hashes.add(fingerprint)
                selected.append(dict(source_id=source, image_sha256=fingerprint))
                counts.update(support[source])

        def satisfy(strata):
            for key in strata:
                for source in by_stratum[key]:
                    if counts[key] >= minimum or len(selected) >= budget:
                        break
                    add(source)
                if counts[key] >= minimum:
                    return

        category_order = lambda key: (-supply[key], key[0], SIZES.index(key[1]))
        attained = set()
        if proxy:
            for size in SIZES:
                choices = [key for key in by_stratum if key[1] == size and supply[key] >= minimum]
                satisfy(sorted(choices, key=lambda key: (key[0] in attained, *category_order(key))))
                attained = {category for (category, _), count in counts.items()
                            if category != gate['person_category_id'] and count >= minimum}
            while len(attained) < gate['minimum_non_person_categories_per_fold']:
                choices = [key for key in by_stratum if key[0] not in attained and supply[key] >= minimum]
                if not choices:
                    break
                satisfy(sorted(choices, key=category_order))
                updated = {category for (category, _), count in counts.items()
                           if category != gate['person_category_id'] and count >= minimum}
                if updated == attained:
                    break
                attained = updated
        for source in source_order:
            if len(selected) >= budget:
                break
            add(source)
        strata = [dict(category=category, size=size, targets=count)
                  for (category, size), count in sorted(counts.items()) if count >= minimum]
        non_person = [entry for entry in strata if entry['category'] != gate['person_category_id']]
        passed = len(selected) == budget and (not proxy or (
            {row['size'] for row in non_person} == set(SIZES)
            and len({row['category'] for row in non_person}) >= gate['minimum_non_person_categories_per_fold']))
        evidence[role] = dict(
            source_pool=len(source_order), chosen=len(selected), required=budget, reportable_strata=strata,
            non_person_capacity=[dict(category=category, size=size, targets=supply[category, size])
                                 for category, size in sorted(by_stratum)],
            passed=passed,
        )
        taken[role] = dict(images=selected, source_and_known_content_feasible=passed)
    return taken, evidence


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'inputs', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--inputs-sha256', required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    inputs = checked(args.inputs, args.inputs_sha256)
    capacity_plan = checked(**inputs['plan'])
    if ((plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
         plan['budget']['optimizer_updates'], plan['budget']['rtx3090_count']) != ('s-owodb', 1, False, 0, 0, 0)
            or inputs['documented_history']['prior_crossed_evaluation_seal'] != plan['prior_crossed_evaluation_seal']
            or args.output.exists()):
        raise ValueError('Expected the registered fresh S Task 1 stratified audit and new output')
    if capacity_plan['capacity_target'] != {
        'visible_images_per_fold': plan['stratification']['visible_images_per_fold'],
        'proxy_images_per_fold': plan['stratification']['proxy_images_per_fold'],
        'minimum_proxy_annotations_per_size_per_fold': plan['stratification']['minimum_targets_per_stratum'],
    }:
        raise ValueError('Registered panel capacity does not match the stratified preflight')
    prior = checked(**plan['prior_crossed_evaluation_seal'])
    if prior['formal'] or not prior['content_disjoint'] or prior['state'] != 'complete':
        raise ValueError('Expected the byte-sealed history used for the prior crossed readout')
    manifest, release, roster, historical, exclusions, known_hashes = capacity_inputs(capacity_plan, inputs)
    root = resolve_image_root(Path(capacity_plan['inputs']['manifest']['path']).resolve(), manifest)
    classes = set(manifest['stages'][0]['classes'])
    images = {row['owod_source_id']: row for row in release['images']}
    by_id = {row['id']: row['owod_source_id'] for row in release['images']}
    available = historical - exclusions
    present, support = defaultdict(set), defaultdict(Counter)
    for ann in release['annotations']:
        source = by_id[ann['image_id']]
        category = ann['category_id']
        if category not in classes:
            raise ValueError(f'Unreleased S Task 1 category: {category}')
        if source in available:
            present[source].add(category)
            if ordinary(ann):
                support[source][category, box_size(ann)] += 1
    pools = {}
    for fold, spec in roster['folds'].items():
        visible, proxy = map(set, (spec['visible'], spec['masked_proxy']))
        if visible & proxy or visible | proxy != classes:
            raise ValueError(f'Invalid released class roles in {fold}')
        for role, labels in zip(ROLES, (visible, proxy), strict=True):
            pools[f'{fold}/{role}'] = {source for source in support if present[source] <= labels
                                     and (root / images[source]['file_name']).is_file()}
    fit = fit_weights(checked(**inputs['current_materialization']), roster, exclusions, plan['weights']['strength'])
    picks, evidence = witness(pools, support, images, root, known_hashes, plan)
    summary = dict(formal=False, model_forwards=0, optimizer_updates=0, plan_sha256=args.plan_sha256,
                   inputs_sha256=args.inputs_sha256, fit=fit, prospective_roles=evidence)
    if not all(row['passed'] for row in evidence.values()):
        write_json(args.output, dict(summary, state='blocked', reason='insufficient_joint_stratified_support'))
        return
    staged = dict(witness=picks, eligible_sources={key: [item['source_id'] for item in row['images']]
                                                  for key, row in picks.items()})
    print('Stratified witnesses meet the registered support; verifying protected image bytes', flush=True)
    result = seal_panels(capacity_plan, inputs, plan, staged, args.output)
    write_json(args.output, dict(summary, state='complete', **result))


if __name__ == '__main__':
    main()
