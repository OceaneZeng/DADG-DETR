"""Join crossed S Task 1 coverage changes to released fit annotation support."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.screening_data import write_json


STAGES = ('dense', 'shortlist', 'active')


def fit_support(cohort, reference, labels):
    payload = checked(reference['path'], reference['sha256'])
    images = payload['images']
    if ([row['owod_source_id'] for row in images] != cohort['source_ids']
            or [row['id'] for row in images] != cohort['image_ids'] or len(images) != reference['images']
            or {ann['category_id'] for ann in payload['annotations']} != set(labels)):
        raise ValueError('Changed visible-only fit roles or image identities')
    counts, distinct = Counter(), defaultdict(set)
    for ann in payload['annotations']:
        if any(ann.get(flag) for flag in ('difficult', 'iscrowd', 'ignore')):
            continue
        width, height = ann['bbox'][2:]
        area = width * height
        size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
        key = (ann['category_id'], size)
        counts[key] += 1
        distinct[key].add(ann['image_id'])
    return counts, distinct


def join(report, support, labels):
    counts, distinct = support
    strata = defaultdict(Counter)
    for row in report['targets'].values():
        category, size = row['category'], row['size']
        if category not in labels:
            raise ValueError(f'Target category was not released to the crossed fit: {category}')
        summary = strata[(category, size)]
        summary['targets'] += 1
        for stage in STAGES:
            old, new = row['original'][stage] > .50, row['crossed'][stage] > .50
            summary.update({f'{stage}_original': old, f'{stage}_crossed': new,
                            f'{stage}_gained': new and not old, f'{stage}_lost': old and not new})
    if dict(sum(strata.values(), Counter())) != {key: value for key, value in report['sizes']['all'].items() if value}:
        raise ValueError('The fit-support strata changed the archived crossed counts')
    return dict(strata=[dict(category=category, size=size, fit_annotations=counts[(category, size)],
                             fit_images=len(distinct[(category, size)]), crossed=dict(summary))
                        for (category, size), summary in sorted(strata.items()) if summary['targets'] >= 30],
                below_minimum_targets=sum(row['targets'] for row in strata.values() if row['targets'] < 30),
                total_targets=sum(row['targets'] for row in strata.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = checked(args.inputs, args.inputs_sha256)
    plan = checked(**inputs['plan'])
    if ((plan['protocol'], plan['task'], plan['formal'], plan['budget']['model_forwards'],
         plan['budget']['optimizer_updates']) != ('s-owodb', 1, False, 0, 0) or args.output.exists()):
        raise ValueError('Expected a new output for the registered S Task 1 evidence inventory')
    for key in ('crossed_result', 'reference_rosters', 'reference_roles'):
        if inputs[key]['sha256'] != plan[key]['sha256']:
            raise ValueError(f'Changed preregistered evidence: {key}')
    rosters = checked(**inputs['reference_rosters'])
    roles = checked(**inputs['reference_roles'])
    crossed = checked(**inputs['crossed_result'])
    if (roles['plan_sha256'] != inputs['reference_rosters']['sha256'] or crossed['state'] != 'complete'
            or crossed['formal'] or crossed['decision'] != 'separate_within_fold_supervision_study'):
        raise ValueError('Changed sealed S roles or crossed decision')
    folds = {}
    for fold, row in crossed['folds'].items():
        opposite = row['checkpoint_fold']
        scope = rosters['folds'][opposite]
        if opposite == fold or set(scope['visible']) != set(rosters['folds'][fold]['masked_proxy']):
            raise ValueError('Changed complementary fold classes')
        report = checked(row['path'], row['sha256'])
        if report['sizes'] != row['sizes']:
            raise ValueError('Changed archived stratum counts')
        support = fit_support(scope['fit'], roles['folds'][f'{opposite}/fit'], scope['visible'])
        folds[fold] = dict(checkpoint_fold=opposite, **join(report, support, set(scope['visible'])))
    historical = {}
    for key, reference in inputs['historical'].items():
        if reference['sha256'] != plan['historical'][key]['sha256']:
            raise ValueError(f'Changed historical evidence: {key}')
        report = checked(**reference)
        historical[key] = dict(gate_passed=report.get('passed', report.get('reaches_gate')),
                               plan_sha256=report['plan_sha256'])
    if historical.keys() != plan['historical'].keys():
        raise ValueError('Incomplete historical evidence coverage')
    write_json(args.output, dict(state='complete', formal=False, model_forwards=0, optimizer_updates=0,
                                 plan_sha256=inputs['plan']['sha256'], inputs_sha256=args.inputs_sha256,
                                 folds=folds, historical=historical))


if __name__ == '__main__':
    main()
