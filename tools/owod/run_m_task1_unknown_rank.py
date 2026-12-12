"""G1-6-5. Add a joint top-50 margin to the sealed M Task 1 coverage recipe."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import UNKNOWN_LOG_MARGIN, UNKNOWN_RANK_CUTOFF, UNKNOWN_RANK_WEIGHT
from models.graph_local.instance_proposals import COVERAGE_RANK_MARGIN, COVERAGE_RANK_WEIGHT
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.audit_m_task1_assignment import reconcile, replay
from tools.owod.gnn_calibration import load_detector
from tools.owod.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.run_m_task1_clean_parent import training_args
from tools.owod.run_m_task1_coverage_rank import candidate_args, compare, preflight, train
from tools.owod.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run
from tools.owod.trace_m_task1_unknown_misses import sealed_panels


def rank_args(plan, output, device):
    args = candidate_args(plan, output, device)
    args.output_dir = str(output / 'unknown_rank' / 'increment')
    args.screen_unknown_rank = True
    return args


def references(plan):
    # The audit replayed both archived arms exactly. No prior detector initializes this run.
    prior = read_json(verified(plan['prior_plan']))
    baseline = read_json(verified(plan['prior_comparison']))
    audit = read_json(verified(plan['audit_comparison']))
    fixed = ('manifest', 'backbone', 'screening', 'fit', 'known_holdout', 'panel_seal',
             'budget', 'control', 'coverage_rank', 'gates', 'evaluation', 'instance_mode',
             'protocol', 'task', 'formal', 'author_test_evaluations', 'extension_sha256')
    if (any(plan[k] != prior[k] for k in fixed) or prior['roadmap_id'] != 'G1-6-4'
            or baseline['plan_sha256'] != plan['prior_plan']['sha256']
            or baseline['commit'] != prior['commit'] or baseline['torch_version'] != str(torch.__version__)
            or audit['commit'] != plan['audit_commit'] or audit['batch_size'] != 2):
        raise ValueError('Unmatched G1-6-4 arm or audit')
    for arm in ('control', 'coverage'):
        if baseline[arm]['known_ap50'] != audit[arm]['known']['known_ap50']:
            raise ValueError('Known-only replay mismatch')
        for label, panel in baseline[arm]['panels'].items():
            if any(v != audit[arm][label][k] for k, v in panel.items() if k != 'coverage'):
                raise ValueError(f'Proxy replay mismatch: {arm}/{label}')
            verified(plan['audit_rows'][arm][label])
    return baseline


def evaluate(plan, output, receipt, checkpoint):
    args = training_args(plan, 'control', output, 'cuda')
    configure_run(args)
    model, _ = load_detector(args, checkpoint, torch.device('cuda'))
    model.eval()
    selector = model.detr.transformer.instance_proposals
    if selector.rank_within_level or selector.match_encoder_counts or selector.shortlist_multiplier != 12:
        raise ValueError('Changed selector')
    directory = output / 'unknown_rank'
    known, _ = replay(model, args, 'known_holdout', plan['known_holdout'], 'unknown_rank', None)
    panels, paired = {}, {}
    for label, panel in receipt['panels'].items():
        trace = {}
        metrics, rows = replay(model, args, label, panel, 'unknown_rank', None, coverage_trace=trace)
        if len(rows) != metrics['unknown_gt']:
            raise ValueError('Missing proxy annotation')
        panels[label] = metrics
        write_json(directory / f'{label}-coverage.json', trace)
        write_json(directory / f'{label}-assignments.json', rows)
        paired[label] = {}
        for arm, records in plan['audit_rows'].items():
            source = read_json(verified(records[label]))
            paired[label][arm] = reconcile({int(i): v for i, v in source.items()}, rows,
                                            dict(gt=len(rows)))
    identity = dict(plan_sha256=receipt['plan_sha256'], arm='unknown_rank',
                    checkpoint_sha256=file_sha256(checkpoint))
    endpoint = dict(identity=identity, batch_size=2, known_ap50=known['known_ap50'],
                    known=known, panels=panels, paired_vs_archive=paired)
    write_json(directory / 'endpoint.json', endpoint)
    return endpoint


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    rank = plan['unknown_rank']
    if (plan['commit'] != commit or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']
            or (plan['roadmap_id'], plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'],
                plan['instance_mode']) != ('G1-6-5', 'm-owodb', 1, False, 0, 'matched')
            or plan['budget'] != dict(batch=2, epochs=10, seed=42, steps_per_arm=74480)
            or plan['coverage_rank']['weight'] != COVERAGE_RANK_WEIGHT
            or plan['coverage_rank']['margin'] != COVERAGE_RANK_MARGIN
            or (rank['weight'], rank['log_margin'], rank['topk'])
            != (UNKNOWN_RANK_WEIGHT, UNKNOWN_LOG_MARGIN, UNKNOWN_RANK_CUTOFF)
            or plan['panel_seal'] != plan['previous_preflight']['receipt']):
        raise ValueError('Changed source, ranking loss or screening contract')
    output = cli.output.resolve()
    path = output / 'preflight.json'
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, torch_version=str(torch.__version__))
    with FileLock(str(output / 'screen.lock'), timeout=0):
        if (output / 'comparison.json').exists():
            raise ValueError('Completed endpoint already exists')
        baseline = references(plan)
        if cli.preflight:
            receipt = preflight(plan, output, identity, args=rank_args(plan, output, 'cpu'))
            pin_json(path, receipt)
            print('Verified DINO initialization, splits, archived arms and paired audit', flush=True)
            return
        receipt = read_json(path)
        panels, _ = sealed_panels(plan, read_json(verified(plan['manifest'])))
        if any(receipt[k] != v for k, v in identity.items()) or panels != receipt['panels']:
            raise ValueError('Changed preflight or panel identities')
        smoke()
        checkpoint, training = train(plan, output, receipt, args=rank_args(plan, output, 'cuda'))
        candidate = evaluate(plan, output, receipt, checkpoint)
        control, coverage = baseline['control'], baseline['coverage']
        result = compare(control, candidate, plan['gates'])
        write_json(output / 'comparison.json', dict(
            **identity, run_id=plan['run_id'], protocol='m-owodb', task=1, formal=False,
            author_test_evaluations=0, gpu_uuid=plan['gpu_uuid'], arm_endpoint_round=10, training=training,
            control=control, coverage=coverage, unknown_rank=candidate,
            deltas_vs_coverage=compare(coverage, candidate, plan['gates'])['deltas'], **result))
        print(f'G1-6-5 fixed endpoint: {result}', flush=True)


if __name__ == '__main__':
    main()
