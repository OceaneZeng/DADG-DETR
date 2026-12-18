"""Validate locked stage-zero detectors once on disjoint M training-source panels."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess

from filelock import FileLock
import numpy as np
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.audit_m_task1_assignment import replay
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.run_m_task1_clean_parent import training_args
from tools.owod.diagnostics.run_m_task1_coverage_rank import compare
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import merge_training, select_images, subset, write_json
from tools.owod.strict_setting import configure_run


ARMS = ('control', 'proposal_gradient', 'level_alignment')
PANELS = {'holdout1024': 1024, 'reference128': 128}


def independent_panels(manifest_path, old, seed):
    """Reproduce the original source policy with a new seed and old panels blocked."""
    manifest, first = stage_files(manifest_path, 0)
    _, second = stage_files(manifest_path, 1)
    root = resolve_image_root(manifest_path, manifest)
    train = read_json(first['increment_train'])
    # All released images belong to fit or known validation. Only identities
    # and fingerprints of the official test images enter the exclusion set.
    excluded = train['images'] + read_json(first['full_val'])['images']
    names = {alias(item['owod_source_id']) for item in excluded}
    digests = {file_sha256(root / item['file_name']) for item in excluded}
    if set(old) != set(PANELS):
        raise ValueError('Missing historical panel')
    for label, spec in old.items():
        prior = spec['image_sha256']
        if len(prior) != PANELS[label]:
            raise ValueError('Wrong number of historical images')
        names.update(map(alias, prior))
        digests.update(prior.values())
    blocked = dict(names=len(names), sha256=len(digests))
    combined = merge_training([train, read_json(second['increment_train'])])
    eligible = {}
    for image in combined['images']:
        name = image['owod_source_id']
        if alias(name) in names:
            continue
        digest = file_sha256(root / image['file_name'])
        if digest in digests:
            continue
        names.add(alias(name))
        digests.add(digest)
        eligible[name] = digest
    active = manifest['stages'][1]['active_classes']
    source = subset(combined, eligible, active)
    chosen, panels = set(), {}
    for label, count in PANELS.items():
        ids = select_images(source, count, manifest['stages'][1]['classes'], seed, excluded=chosen)
        chosen.update(ids)
        panels[label] = (subset(source, ids, active), {n: eligible[n] for n in sorted(ids)})
    return panels, dict(blocked=blocked, candidates=len(eligible), seed=seed)


def validate_sources(plan):
    prior = read_json(verified(plan['prior_plan']))
    comparison = read_json(verified(plan['prior_comparison']))
    if (prior['roadmap_id'] != 'G1-6-10' or not comparison['passed']
            or (prior['protocol'], prior['task'], prior['formal'], prior['author_test_evaluations'],
                prior['instance_mode']) != ('m-owodb', 1, False, 0, 'matched')
            or prior['budget'] != dict(batch=2, epochs=10, seed=42, steps_per_arm=74480)
            or not all(comparison['checks'].values()) or comparison['commit'] != prior['commit']
            or comparison['plan_sha256'] != plan['prior_plan']['sha256']
            or comparison['torch_version'] != str(torch.__version__)
            or prior['extension_sha256'] != file_sha256(Path(MSDA.__file__))
            or prior['gates'] != plan['design']['gates'] or prior['manifest'] != plan['design']['manifest']
            or any(prior[k] != plan['design'][k] for k in ('panel_seal', 'fit', 'known_holdout'))
            or (plan['roadmap_id'], plan['optimizer_updates'], plan['author_test_evaluations'],
                plan['design']['budget']['selection_seed']) != ('G1-6-10v', 0, 0, 43)):
        raise ValueError('Unmatched locked validation inputs')
    for arm in ARMS:
        record = plan['checkpoints'][arm]
        if (comparison[arm]['identity']['checkpoint_sha256'] != record['sha256']
                or record['sha256'] != plan['design']['checkpoints'][arm]['sha256']
                or comparison[arm]['batch_size'] != 2):
            raise ValueError(f'Unmatched frozen checkpoint: {arm}')
        verified(record)
    return prior, comparison


def seal(plan, prior, output, identity):
    manifest_path = verified(prior['manifest'])
    _, files = stage_files(manifest_path, 0)
    fit, known = [read_json(verified(prior[k]))['images'] for k in ('fit', 'known_holdout')]

    def identities(rows):
        return {(r['owod_source_id'], r['file_name']) for r in rows}

    if (len(fit), len(known)) != (14896, 1655) or identities(fit + known) != identities(
            read_json(files['increment_train'])['images']):
        raise ValueError('Unexpected released data coverage')
    old = read_json(verified(prior['panel_seal']))['panels']
    for record in old.values():
        verified(record)
    panels, inventory = independent_panels(manifest_path, old, plan['design']['budget']['selection_seed'])
    records = {}
    for label, (data, fingerprints) in panels.items():
        path = output / 'seal' / f'{label}.json'
        pin_json(path, data)
        records[label] = dict(path=str(path), sha256=file_sha256(path), image_sha256=fingerprints)
    pin_json(output / 'seal.json', dict(identity, inventory=inventory, panels=records))
    print('Independent panels sealed', inventory, flush=True)


def check_batch(samples, targets, values, scores, original):
    if (scores.shape != (2, 100, 21) or not np.isfinite(scores).all()
            or not torch.isfinite(values['pred_boxes']).all()
            or any(len(item['top_indices']) != 50 for item in original)):
        raise ValueError('Invalid native predictions or batch dimensions')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seal', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    output = cli.output.resolve()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if plan['commit'] != commit or (output / 'comparison.json').exists():
        raise ValueError('Wrong source or existing terminal')
    identity = dict(run_id=plan['run_id'], commit=commit, plan_sha256=cli.plan_sha256,
                    batch_size=2, optimizer_updates=0, author_test_evaluations=0, formal=False)
    with FileLock(str(output / 'audit.lock'), timeout=0):
        prior, comparison = validate_sources(plan)
        if cli.seal:
            if plan.get('gpu_uuid') or (output / 'preflight.json').exists():
                raise ValueError('Seal before allocating the evaluation device')
            seal(plan, prior, output, identity)
            return
        initial = read_json(verified(plan['seal_plan']))
        receipt = read_json(verified(plan['seal_receipt']))
        if (initial != {k: v for k, v in plan.items() if k not in ('seal_plan', 'seal_receipt', 'gpu_uuid')}
                or receipt['plan_sha256'] != plan['seal_plan']['sha256'] or receipt['commit'] != commit
                or receipt['run_id'] != plan['run_id'] or set(receipt['panels']) != set(PANELS)
                or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')):
            raise ValueError('Changed validation seal or device')
        smoke()
        args = training_args(prior, 'control', output, 'cuda')
        configure_run(args)
        if (args.batch_size, args.num_queries, args.owod_max_detections, args.owod_evaluation['iou_threshold'],
                args.owod_evaluation['ap_mode']) != (2, 100, 50, .5, 'integral'):
            raise ValueError('Changed prediction or evaluation settings')
        for label, spec in receipt['panels'].items():
            data = read_json(verified(spec))
            hashes = {im['owod_source_id']: file_sha256(Path(args.owod_image_root) / im['file_name'])
                      for im in data['images']}
            if len(hashes) != PANELS[label] or hashes != spec['image_sha256']:
                raise ValueError('Changed panel content')
        report = dict(identity, gpu_uuid=plan['gpu_uuid'], known_source='archived_known_holdout',
                      selection_seed=receipt['inventory']['seed'], seal_sha256=plan['seal_receipt']['sha256'])
        pin_json(output / 'preflight.json', report)
        for arm in ARMS:
            config = plan['checkpoints'][arm]
            model, _ = load_detector(args, verified(config), torch.device('cuda'))
            model.eval()
            selector = model.detr.transformer.instance_proposals
            if selector.rank_within_level or selector.match_encoder_counts or selector.shortlist_multiplier != 12:
                raise ValueError('Changed native proposal selection')
            panels = {}
            for label, spec in receipt['panels'].items():
                coverage = {}
                panels[label], assignments = replay(model, args, label, spec, arm, None, coverage_trace=coverage,
                                                    observe_batch=check_batch)
                if len(assignments) != panels[label]['unknown_gt']:
                    raise ValueError('Incomplete annotation coverage')
                write_json(output / arm / f'{label}-coverage.json', coverage)
                write_json(output / arm / f'{label}-assignments.json', assignments)
            report[arm] = dict(known_ap50=comparison[arm]['known_ap50'], panels=panels,
                               checkpoint_sha256=config['sha256'])
            write_json(output / arm / 'endpoint.json', report[arm])
            del model
        candidate = report['level_alignment']
        report.update(compare(report['control'], candidate, prior['gates']))
        report['deltas_vs_proposal_gradient'] = compare(report['proposal_gradient'], candidate,
                                                       prior['gates'])['deltas']
        write_json(output / 'comparison.json', report)
        print('Fresh panels', report['checks'], report['deltas'], flush=True)


if __name__ == '__main__':
    main()
