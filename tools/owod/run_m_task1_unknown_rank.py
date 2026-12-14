"""Compare discovery ranking and proposal supervision on sealed M Task 1 panels."""

from argparse import ArgumentParser
import math
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import UNKNOWN_LOG_MARGIN, UNKNOWN_RANK_CUTOFF, UNKNOWN_RANK_WEIGHT
from models.graph_local.instance_proposals import (
    COVERAGE_RANK_MARGIN, COVERAGE_RANK_WEIGHT, LEVEL_ALIGNMENT_IOU, LEVEL_ALIGNMENT_WEIGHT,
)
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


ARMS = {'G1-6-5': 'unknown_rank', 'G1-6-6': 'joint_rank', 'G1-6-7': 'class_margin',
        'G1-6-8': 'proposal_balance', 'G1-6-9': 'proposal_gradient', 'G1-6-10': 'level_alignment'}


def proposal_size_weights(plan):
    """Normalize over ordinary released training instances before augmentation."""
    fit = read_json(verified(plan['fit']))
    dims = {im['id']: (im['width'], im['height']) for im in fit['images']}
    counts = [0, 0, 0]
    for ann in fit['annotations']:
        if ann.get('iscrowd') or ann.get('ignore') or ann.get('difficult'):
            continue
        if ann['category_id'] not in plan['active_classes']:
            raise ValueError('Unexpected unreleased category in proposal fit')
        width, height = dims[ann['image_id']]
        x, y, w, h = ann['bbox']
        if max(x, 0) >= min(x + w, width) or max(y, 0) >= min(y + h, height):
            continue
        counts[int(w * h >= 32**2) + int(w * h >= 96**2)] += 1
    balance = plan['proposal_size_balance']
    if counts != balance['counts'] or min(counts) <= 0:
        raise ValueError('Changed training-source size counts')
    scale = sum(counts) / sum(math.sqrt(n) for n in counts)
    weights = [scale / math.sqrt(n) for n in counts]
    if weights != balance['weights']:
        raise ValueError('Changed proposal size weights')
    return weights


def rank_args(plan, output, device):
    args = candidate_args(plan, output, device)
    arm = ARMS[plan['roadmap_id']]
    if arm != 'unknown_rank':
        args.screen_matched_rank = True
    if arm in ('class_margin', 'proposal_balance', 'proposal_gradient', 'level_alignment'):
        args.screen_detach_matched_objectness = True
    if arm in ('proposal_balance', 'proposal_gradient', 'level_alignment'):
        args.screen_proposal_size_weights = proposal_size_weights(plan)
    if arm in ('proposal_gradient', 'level_alignment'):
        args.screen_isolate_proposal_balance = True
    if arm == 'level_alignment':
        args.screen_level_alignment = True
    args.output_dir = str(output / arm / 'increment')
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
    candidate = ARMS[plan['roadmap_id']]
    if candidate != 'unknown_rank':
        matched = plan['matched_rank']
        previous = read_json(verified(plan['previous_arm_plan']))
        endpoint = read_json(verified(plan['previous_arm_comparison']))
        admission = read_json(verified(plan['known_admission']))
        if (previous['roadmap_id'] != 'G1-6-5'
                or any(plan[k] != previous[k] for k in (*fixed, 'unknown_rank', 'prior_comparison'))
                or endpoint['plan_sha256'] != plan['previous_arm_plan']['sha256']
                or endpoint['unknown_rank']['known'] != admission['unknown_rank']['actual']
                or (matched['weight'], matched['log_margin'], matched['topk'])
                != (UNKNOWN_RANK_WEIGHT, UNKNOWN_LOG_MARGIN, UNKNOWN_RANK_CUTOFF)):
            raise ValueError('Changed G1-6-5 reference, admission evidence or matched loss')
        for record in plan['audit_rows']['unknown_rank'].values():
            verified(record)
        baseline['unknown_rank'] = endpoint['unknown_rank']
    if candidate in ('class_margin', 'proposal_balance', 'proposal_gradient', 'level_alignment'):
        joint = read_json(verified(plan['joint_arm_plan']))
        result = read_json(verified(plan['joint_arm_comparison']))
        if (joint['roadmap_id'] != 'G1-6-6' or result['commit'] != joint['commit']
                or result['plan_sha256'] != plan['joint_arm_plan']['sha256']
                or result['run_id'] != joint['run_id'] or result['unknown_rank'] != baseline['unknown_rank']
                or result['joint_rank']['batch_size'] != 2 or result['arm_endpoint_round'] != 10
                or any(plan[k] != joint[k] for k in (*fixed, 'unknown_rank', 'previous_arm_comparison',
                                                      'previous_arm_plan', 'known_admission'))
                or any(matched[k] != joint['matched_rank'][k] for k in ('weight', 'topk', 'log_margin', 'source'))
                or matched['detach_matched_objectness'] is not True):
            raise ValueError('Changed direct G1-6-6 reference or matched gradient contract')
        for record in plan['audit_rows']['joint_rank'].values():
            verified(record)
        baseline['joint_rank'] = result['joint_rank']
    if candidate in ('proposal_balance', 'proposal_gradient', 'level_alignment'):
        direct = read_json(verified(plan['class_arm_plan']))
        reference = read_json(verified(plan['class_arm_comparison']))
        if (direct['roadmap_id'] != 'G1-6-7' or reference['commit'] != direct['commit']
                or reference['plan_sha256'] != plan['class_arm_plan']['sha256']
                or reference['run_id'] != direct['run_id'] or reference['joint_rank'] != baseline['joint_rank']
                or reference['class_margin']['batch_size'] != 2 or reference['arm_endpoint_round'] != 10
                or any(plan[k] != direct[k] for k in (*fixed, 'unknown_rank', 'matched_rank',
                                                       'joint_arm_plan', 'joint_arm_comparison'))):
            raise ValueError('Changed G1-6-7 class-margin reference')
        for record in plan['audit_rows']['class_margin'].values():
            verified(record)
        baseline['class_margin'] = reference['class_margin']
    if candidate in ('proposal_gradient', 'level_alignment'):
        direct = read_json(verified(plan['balance_arm_plan']))
        reference = read_json(verified(plan['balance_arm_comparison']))
        if (direct['roadmap_id'] != 'G1-6-8' or reference['commit'] != direct['commit']
                or reference['plan_sha256'] != plan['balance_arm_plan']['sha256']
                or reference['run_id'] != direct['run_id'] or reference['class_margin'] != baseline['class_margin']
                or reference['proposal_balance']['batch_size'] != 2 or reference['arm_endpoint_round'] != 10
                or plan['proposal_gradient']['heads_only'] is not True
                or any(plan[k] != direct[k] for k in (*fixed, 'unknown_rank', 'matched_rank',
                                                       'class_arm_plan', 'class_arm_comparison',
                                                       'proposal_size_balance'))):
            raise ValueError('Changed G1-6-8 proposal balance reference or gradient isolation')
        for record in plan['audit_rows']['proposal_balance'].values():
            verified(record)
        baseline['proposal_balance'] = reference['proposal_balance']
    if candidate == 'level_alignment':
        direct = read_json(verified(plan['gradient_arm_plan']))
        reference = read_json(verified(plan['gradient_arm_comparison']))
        factors = read_json(verified(plan['score_factor_comparison']))
        align = plan['level_alignment']
        if (direct['roadmap_id'] != 'G1-6-9' or reference['commit'] != direct['commit']
                or reference['plan_sha256'] != plan['gradient_arm_plan']['sha256']
                or reference['run_id'] != direct['run_id']
                or reference['proposal_balance'] != baseline['proposal_balance']
                or reference['proposal_gradient']['batch_size'] != 2 or reference['arm_endpoint_round'] != 10
                or any(plan[k] != direct[k] for k in (*fixed, 'unknown_rank', 'matched_rank',
                                                       'balance_arm_plan', 'balance_arm_comparison',
                                                       'proposal_size_balance', 'proposal_gradient'))
                or (align['weight'], align['iou_threshold']) != (LEVEL_ALIGNMENT_WEIGHT, LEVEL_ALIGNMENT_IOU)
                or factors['run_id'] != plan['score_factor_run_id'] or factors['optimizer_updates'] != 0
                or factors['author_test_evaluations'] != 0 or factors['batch_size'] != 2
                or plan['diagnostic_decision'] != 'mixed_or_unreliable'):
            raise ValueError('Changed proposal-gradient reference, paired replay or level alignment')
        for label, record in plan['audit_rows']['proposal_gradient'].items():
            verified(record)
            for arm in ('proposal_balance', 'proposal_gradient'):
                expected = reference[arm]['panels'][label]
                if factors[arm]['panels'][label] != {k: v for k, v in expected.items() if k != 'coverage'}:
                    raise ValueError('Paired score audit does not match the archived metrics')
        baseline['proposal_gradient'] = reference['proposal_gradient']
    return baseline


def evaluate(plan, output, receipt, checkpoint):
    args = training_args(plan, 'control', output, 'cuda')
    configure_run(args)
    model, _ = load_detector(args, checkpoint, torch.device('cuda'))
    model.eval()
    selector = model.detr.transformer.instance_proposals
    if selector.rank_within_level or selector.match_encoder_counts or selector.shortlist_multiplier != 12:
        raise ValueError('Changed selector')
    name = ARMS[plan['roadmap_id']]
    directory = output / name
    if name != 'unknown_rank':
        from tools.owod.audit_m_task1_known_admission import replay as known_replay
        from tools.owod.gnn_calibration import build_calibration_dataset
        data = build_calibration_dataset(Path(args.owod_image_root), verified(plan['known_holdout']), args.lightweight)
        diagnostic, assignments = known_replay(name, model, args, data, None)
        known = diagnostic['actual']
        write_json(directory / 'known-admission.json', diagnostic)
        write_json(directory / 'known-assignments.json', assignments)
    else:
        known, _ = replay(model, args, 'known_holdout', plan['known_holdout'], name, None)
    panels, paired = {}, {}
    for label, panel in receipt['panels'].items():
        trace = {}
        metrics, rows = replay(model, args, label, panel, name, None, coverage_trace=trace)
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
    identity = dict(plan_sha256=receipt['plan_sha256'], arm=name,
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
            or plan['roadmap_id'] not in ARMS
            or (plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'],
                plan['instance_mode']) != ('m-owodb', 1, False, 0, 'matched')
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
        for prior in ('unknown_rank', 'joint_rank', 'class_margin', 'proposal_balance', 'proposal_gradient'):
            if prior in baseline:
                result[prior] = baseline[prior]
                result[f'deltas_vs_{prior}'] = compare(baseline[prior], candidate, plan['gates'])['deltas']
        result[candidate['identity']['arm']] = candidate
        write_json(output / 'comparison.json', dict(
            **identity, run_id=plan['run_id'], protocol='m-owodb', task=1, formal=False,
            author_test_evaluations=0, gpu_uuid=plan['gpu_uuid'], arm_endpoint_round=10, training=training,
            control=control, coverage=coverage,
            deltas_vs_coverage=compare(coverage, candidate, plan['gates'])['deltas'], **result))
        print(f"{plan['roadmap_id']} fixed endpoint: {result['checks']} {result['deltas']}", flush=True)


if __name__ == '__main__':
    main()
