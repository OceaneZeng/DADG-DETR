"""Stratify the fixed S Task 1 proposal misses by held-out pixel box size."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from tools.owod.protocol import file_sha256, read_json
from tools.owod.screening_data import write_json


SIZES = ('small', 'medium', 'large')
STAGES = ('dense', 'shortlist', 'active')
GROUPS = ('fixed_proxy_miss_bucket', 'visible_reference')
MISS_BUCKET = 'no_active_encoder_geometry_and_no_final_geometry'


def checked(path, sha256):
    path = Path(path)
    if file_sha256(path) != sha256:
        raise ValueError(f'Changed sealed source: {path}')
    return read_json(path)


def stratify(trace, holdout, expected):
    annotations = {row['id']: row for row in holdout['annotations']
                   if not any(row.get(flag) for flag in ('difficult', 'iscrowd', 'ignore'))}
    targets = trace['targets']
    if len(targets) != len(annotations) or {row['annotation_id'] for row in targets} != annotations.keys():
        raise ValueError('Archived trace and holdout have different annotation identities')
    counts = {group: {size: Counter() for size in SIZES} for group in GROUPS}
    maxima = {int(key): values for key, values in trace['proposal_max_iou'].items()}
    used = set()
    for row in targets:
        key = row['annotation_id']
        annotation = annotations[key]
        if (annotation['category_id'], annotation['image_id']) != (row['category'], row['image_id']):
            raise ValueError(f'Changed annotation category or image: {key}')
        if row['role'] == 'visible':
            group = 'visible_reference'
        elif row['role'] == 'released_masked_proxy' and row['miss_bucket'] == MISS_BUCKET:
            group = 'fixed_proxy_miss_bucket'
        else:
            continue
        used.add(key)
        dense, shortlist, active = [maxima[key][stage] for stage in STAGES]
        if not 0 <= active <= shortlist <= dense <= 1 or (active > .5) != row['encoder_hit']:
            raise ValueError(f'Changed nested proposal coverage: {key}')
        width, height = annotation['bbox'][2:]
        area = width * height
        size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
        counts[group][size].update(targets=1, dense=dense > .5, shortlist=shortlist > .5, active=active > .5)
    if maxima.keys() != used:
        raise ValueError('Unexpected target in the archived proposal maxima')
    for group, strata in counts.items():
        total = sum(strata.values(), Counter())
        if (dict(targets=total['targets'], hits={stage: total[stage] for stage in STAGES}) != expected[group]):
            raise ValueError(f'Stratified counts did not reproduce {group}')
        for values in strata.values():
            values.update(no_dense=values['targets'] - values['dense'],
                          outside_shortlist=values['dense'] - values['shortlist'],
                          shortlist_not_active=values['shortlist'] - values['active'])
    return counts


def size_effect(folds):
    proxy = {fold: groups['fixed_proxy_miss_bucket'] for fold, groups in folds.items()}
    pooled = {size: sum(strata[size]['targets'] for strata in proxy.values()) for size in SIZES}
    weights = {size: count / sum(pooled.values()) for size, count in pooled.items() if count}
    raw = {fold: sum(row['dense'] for row in strata.values()) / sum(row['targets'] for row in strata.values())
           for fold, strata in proxy.items()}
    result = dict(pooled_weights=weights, raw=raw, raw_gap=abs(raw['visible_even'] - raw['visible_odd']))
    if any(strata[size]['targets'] < 30 for strata in proxy.values() for size in weights):
        return dict(result, outcome='insufficient_common_size_support')
    adjusted = {fold: sum(weight * strata[size]['dense'] / strata[size]['targets'] for size, weight in weights.items())
                for fold, strata in proxy.items()}
    gap = abs(adjusted['visible_even'] - adjusted['visible_odd'])
    outcome = 'size_composition_sensitive' if gap <= result['raw_gap'] / 2 else 'residual_fold_difference'
    return dict(result, standardized=adjusted, standardized_gap=gap, outcome=outcome)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    source = checked(**plan['source_comparison'])
    if (plan['protocol'], plan['task'], plan['formal'], source['state'], source['formal'],
            source['dense_plan_sha256'], source['model_forwards'], source['optimizer_updates']) != (
            's-owodb', 1, False, 'complete', False, plan['source_dense_plan_sha256'], 2048, 0):
        raise ValueError('Expected the sealed frozen S Task 1 dense readout')
    folds = {}
    for fold in ('visible_even', 'visible_odd'):
        record = source['folds'][fold]
        trace = checked(record['path'], record['sha256'])
        heldout = checked(**plan['heldout'][fold])
        folds[fold] = stratify(trace, heldout, record['dense_coverage'])
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, dict(state='complete', formal=False, plan_sha256=args.plan_sha256,
                                 model_forwards=0, optimizer_updates=0, folds=folds, size_effect=size_effect(folds)))


if __name__ == '__main__':
    main()
