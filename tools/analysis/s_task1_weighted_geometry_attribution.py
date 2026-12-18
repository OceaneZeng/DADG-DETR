"""Compare fixed S Task 1 dense and typed Top-50 target traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from filelock import FileLock

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.screening_data import write_json


def compare_targets(control, weighted):
    before, after = control['targets'], weighted['targets']
    if before.keys() != after.keys():
        raise ValueError('The paired arms must have the same target identities')
    totals, person, groups = Counter(), Counter(), defaultdict(Counter)
    for oid, old in before.items():
        new = after[oid]
        key = old['category'], old['size']
        if key != (new['category'], new['size']):
            raise ValueError(f'Changed category or size for target {oid}')
        if old['typed_top50'] == new['typed_top50']:
            typed = 'retained' if old['typed_top50'] else 'never_matched'
        else:
            typed = 'gained' if new['typed_top50'] else 'lost'
        dense = f'{int(old["dense"])}_to_{int(new["dense"])}'
        changes = dict(targets=1, dense_gain=int(new['dense']) - int(old['dense']))
        changes[f'typed_{typed}'] = 1
        changes[f'typed_{typed}_dense_{dense}'] = 1
        totals.update(changes)
        groups[key].update(changes)
        if old['category'] == 1:
            person.update(changes)
    return dict(totals=dict(totals), person=dict(person),
                by_category_size=[dict(category=category, size=size, **counts)
                                  for (category, size), counts in sorted(groups.items())])


def audit(plan):
    comparison = checked(**plan['comparison'])
    if (comparison['state'], comparison['formal'], comparison['commit']) != ('complete', False, plan['commit']):
        raise ValueError('Changed fixed S comparison')
    folds = {}
    for fold in ('visible_even', 'visible_odd'):
        summary = comparison['folds'][fold]
        reports = {}
        for arm in ('control', 'category_weighted'):
            binding = plan['endpoints'][f'{fold}/{arm}']
            result = checked(**binding)
            if (result['state'], result['formal'], result['commit'], result['fold'], result['arm'],
                    result['model_forwards'], result['optimizer_updates']) != ('complete', False, plan['commit'], fold, arm, 512, 24576):
                raise ValueError(f'Changed fixed endpoint: {fold}/{arm}')
            if binding['sha256'] != summary['arms'][arm]['sha256'] or result['metrics'] != summary['arms'][arm]['metrics']:
                raise ValueError(f'Endpoint differs from the verified comparison: {fold}/{arm}')
            reports[arm] = result
        control, weighted = reports['control'], reports['category_weighted']
        old, new = control['metrics'], weighted['metrics']
        folds[fold] = dict(**compare_targets(control, weighted), gate_passed=summary['gate_passed'],
                           dense_macro_gain=summary['dense_macro_gain'],
                           proxy_top50_macro_gain=summary['proxy_top50_macro_gain'],
                           metric_deltas={key: new[key] - old[key] for key in old})
    return folds


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    cli = parser.parse_args()
    plan = checked(cli.plan, cli.plan_sha256)
    if (plan['protocol'], plan['task'], plan['formal'], plan['budget']) != (
            's-owodb', 1, False, dict(detector_forwards=0, optimizer_updates=0, new_gpu_count=0)):
        raise ValueError('Expected the registered read-only S Task 1 attribution')
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output.parent / 'run.lock'), timeout=0):
        if cli.output.exists():
            raise FileExistsError(cli.output)
        folds = audit(plan)
        write_json(cli.output, dict(state='complete', formal=False, used_for_selection=False,
                                    plan_sha256=cli.plan_sha256, folds=folds, **plan['budget']))


if __name__ == '__main__':
    main()
