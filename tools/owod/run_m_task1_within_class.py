"""G1-6-11. One additional training objective on the fixed G1-6-10r split."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import UNKNOWN_RANK_WEIGHT
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.probe_formal_top50_coverage import verified
from tools.owod.run_m_task1_clean_parent import preflight_arm
from tools.owod.run_m_task1_coverage_rank import compare, train
from tools.owod.run_m_task1_fresh_split import (
    CANDIDATE, CONTROL, evaluate, locked_sources, make_screen, model_args,
)
from tools.owod.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.run_s_task1_fresh_reference import pin_json
from tools.owod.validate_m_task1_independent_panels import PANELS


ARM = 'within_class_rank'


def arguments(base, output, device):
    args = model_args(base, output, CANDIDATE, device)
    args.screen_within_class_rank = True
    args.output_dir = str(output / ARM / 'increment')
    return args


def references(plan):
    base = read_json(verified(plan['source_plan']))
    previous = read_json(verified(plan['source_comparison']))
    pre = read_json(verified(plan['source_preflight']))
    dispatch = read_json(verified(plan['source_dispatch']))
    if (base['roadmap_id'] != 'G1-6-10r' or base['run_id'] != previous['run_id']
            or previous['candidate_plan_sha256'] != plan['source_plan']['sha256']
            or previous['plan_sha256'] != plan['source_dispatch']['sha256']
            or dispatch['preflight_sha256'] != plan['source_preflight']['sha256']
            or dispatch['plan_sha256'] != pre['plan_sha256'] or pre['commit'] != base['commit']
            or previous['commit'] != dispatch['commit'] or previous['candidate_commit'] != base['commit']
            or pre['torch_version'] != str(torch.__version__) or pre['split'] != base['split_receipt']
            or previous['passed'] or previous['formal'] or previous['author_test_evaluations']
            or plan['budget'] != base['budget'] or plan['gates'] != base['gates']
            or plan['coefficient'] != UNKNOWN_RANK_WEIGHT or base['formal'] or base['author_test_evaluations']):
        raise ValueError('Changed comparison, prior identity, schedule or supervision')
    for arm, key in ((CONTROL, 'source_dispatch'), (CANDIDATE, 'source_plan')):
        endpoint = read_json(verified(plan['endpoints'][arm]))
        if (endpoint != previous[arm] or endpoint['batch_size'] != 2
                or endpoint['identity']['plan_sha256'] != plan[key]['sha256']):
            raise ValueError(f'Changed {arm} reference')
    if compare(previous[CONTROL], previous[CANDIDATE], base['gates'])['checks'] != previous['checks']:
        raise ValueError('Previous gates do not replay')
    panels = locked_sources(base)
    if panels != pre['panels']:
        raise ValueError('Changed validation panels')
    manifest = verified(base['manifest'])
    root = resolve_image_root(manifest, read_json(manifest))
    for label, spec in panels.items():
        hashes = {im['owod_source_id']: file_sha256(root / im['file_name'])
                  for im in read_json(verified(spec))['images']}
        if len(hashes) != PANELS[label] or hashes != spec['image_sha256']:
            raise ValueError('Changed proxy images')
    for key in ('fit', 'known_holdout', 'screening', 'backbone'):
        verified(base[key])
    return base, pre, previous


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    output = cli.output.resolve()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (plan['commit'] != commit or plan['run_id'] != output.name or plan['roadmap_id'] != 'G1-6-11'
            or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES') or plan['gpu_count'] != 1
            or (plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'])
            != ('m-owodb', 1, False, 0)):
        raise ValueError('Wrong release, commit or device')
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, torch_version=str(torch.__version__))
    with FileLock(str(output / 'screen.lock'), timeout=0):
        if (output / 'comparison.json').exists():
            raise ValueError('Completed comparison already exists')
        base, pre, prior = references(plan)
        receipt = dict(identity, screening=pre['screening'], panels=pre['panels'], split=pre['split'])
        if cli.preflight:
            split = make_screen(verified(base['manifest']), verified(base['design']['original_known_holdout']),
                                output / 'screen')
            if split != pre['split']:
                raise ValueError('Fresh split changed')
            actual = preflight_arm(base, CONTROL, output, args=arguments(base, output, 'cpu'))
            if actual != pre['screening']:
                raise ValueError('Initial weights, training images or holdout changed')
            pin_json(output / 'preflight.json', receipt)
            print('Verified exact G1-6-10r screening and DINO initialization', actual, flush=True)
            return
        if read_json(output / 'preflight.json') != receipt:
            raise ValueError('Preflight identity changed')
        smoke()
        checkpoint, stats = train(base, output, receipt, args=arguments(base, output, 'cuda'))
        with (output / ARM / 'increment' / 'metrics.jsonl').open() as stream:
            metrics = [json.loads(line) for line in stream]
        for name in ('loss_within_class_rank', 'within_class_unknown_pairs_unscaled',
                     'within_class_known_pairs_unscaled'):
            values = [m['train_' + name] for m in metrics]
            if values[0] != 0 or not all(x > 0 for x in values[1:]):
                raise ValueError(f'Unexpected warmup or inactive loss: {name}')
            stats[name + '_by_epoch'] = values
        candidate = evaluate(base, output, receipt, ARM, checkpoint, stats)
        result = compare(prior[CONTROL], candidate, base['gates'])
        vs_previous = compare(prior[CANDIDATE], candidate, base['gates'])['deltas']
        pin_json(output / 'comparison.json', dict(identity, run_id=plan['run_id'], protocol='m-owodb',
                 task=1, formal=False, author_test_evaluations=0, gpu_uuid=plan['gpu_uuid'],
                 arm_endpoint_round=10, control=prior[CONTROL], within_class_rank=candidate,
                 prior_comparison_sha256=plan['source_comparison']['sha256'],
                 deltas_vs_level_alignment=vs_previous, **result))
        print('G1-6-11 fixed endpoint', result['checks'], result['deltas'], flush=True)


if __name__ == '__main__':
    main()
