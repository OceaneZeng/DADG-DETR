"""Reconcile foreground and novelty factors without changing the recorded detections."""

from argparse import ArgumentParser
from collections import Counter
import math
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch

from main import load_local_checkpoint
from models.graph_local.discovery import make_ema
from models.graph_local.discovery_candidates import flip_samples, saliency_in_boxes, view_matches
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.audit_m_task1_assignment import replay
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.run_m_task1_clean_parent import training_args
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run
from tools.owod.diagnostics.trace_m_task1_unknown_misses import sealed_panels


ARMS = ('proposal_balance', 'proposal_gradient')
BLOCKED = ('outside_top50', 'known_slot_preemption')


def saliency(values):
    return saliency_in_boxes(values['attention_feature'], values['pred_boxes'],
                             values['image_sizes'], values['padded_size'])


class Observation:
    """Preserve the exact native top-k tie choices, independently of refill."""

    def __init__(self, ema):
        self.ema = ema
        self.images = {}

    def __call__(self, samples, targets, values, scores, original):
        flipped = self.ema.forward_teacher(flip_samples(samples))
        partner, consistency, _ = view_matches(values, flipped)
        other = saliency(flipped).gather(1, partner.clamp_min(0)).masked_fill(partner < 0, 0.)
        signals = dict(objectness=values['pred_objectness'].sigmoid(),
                       novelty=values['pred_novelty'].sigmoid(),
                       quality=values['geometry_quality'], consistency=consistency,
                       saliency=saliency(values), flip_saliency=other)
        features = torch.stack(list(signals.values()), dim=-1).cpu().numpy()
        if not np.isfinite(features).all() or scores.shape != (2, 100, 21):
            raise ValueError('Invalid score factors or batch layout')
        for i, target in enumerate(targets):
            image = int(target['image_id'])
            indices = original[i]['top_indices'].cpu().numpy()
            admitted = scores[i].reshape(-1)[indices]
            if (image in self.images or len(indices) != 50 or np.any(np.diff(admitted) > 0)
                    or not np.array_equal(admitted, original[i]['scores'].cpu().numpy())):
                raise ValueError('Ambiguous native admission')
            queries = indices[indices % 21 == 20] // 21
            self.images[image] = dict(cutoff=float(admitted[-1]), cutoff_column=int(indices[-1] % 21),
                                      quota=len(queries), last=int(queries[-1]) if len(queries) else None,
                                      unknown=scores[i, :, -1].tolist(),
                                      **{k: features[i, :, j].tolist() for j, k in enumerate(signals)})

    def attach(self, assignments):
        for row in assignments.values():
            image = self.images[row['image']]
            if image['quota'] != row['native_quota']:
                raise ValueError('Different number of native unknowns')
            row.update(cutoff=image['cutoff'], cutoff_column=image['cutoff_column'])
            if 'query' not in row:
                continue
            q, last = row['query'], image['last']
            if image['unknown'][q] != row['unknown_score']:
                raise ValueError('Different best qualifying query score')
            row['candidate'] = query_signals(image, q)
            row['margin'] = math.log(row['unknown_score'] / row['cutoff'])
            if last is None:
                continue
            row['boundary'] = query_signals(image, last)
            row['gap'] = gap = {k: math.log(image[k][last] / image[k][q])
                                for k in ('objectness', 'novelty')}
            if not math.isclose(sum(gap.values()), math.log(image['unknown'][last] / row['unknown_score']),
                                abs_tol=3e-7):
                raise ValueError('Unknown score does not factorize')


def query_signals(image, q):
    result = {k: v[q] for k, v in image.items() if isinstance(v, list)}
    if not math.isclose(result['objectness'] * result['novelty'], result['unknown'], rel_tol=2e-7):
        raise ValueError('Expected focal unknown score')
    return dict(query=q, **result)


def paired_changes(before, after):
    if before.keys() != after.keys():
        raise ValueError('Different panel annotations')
    changes, dominant = {}, Counter()
    for key, row in after.items():
        prev = before[key]
        if (row['image'], row['size']) != (prev['image'], prev['size']):
            raise ValueError('Different target identity')
        blocked = row['outcome'] in BLOCKED
        if blocked:
            if 'gap' not in row:
                dominant['no_unknown'] += 1
            else:
                obj, nov = row['gap']['objectness'], row['gap']['novelty']
                dominant['tie' if obj == nov else 'objectness' if obj > nov else 'novelty'] += 1
        if 'candidate' not in row or 'candidate' not in prev:
            continue
        delta = {k: math.log(row['candidate'][k] / prev['candidate'][k]) for k in ('objectness', 'novelty')}
        delta['negative_cutoff'] = math.log(prev['cutoff'] / row['cutoff'])
        if not math.isclose(sum(delta.values()), row['margin'] - prev['margin'], abs_tol=3e-7):
            raise ValueError('Native margin change does not reconcile')
        changes[key] = dict(delta, persistent_blocked=blocked and prev['outcome'] in BLOCKED,
                            native_delta=int(row['native_hit']) - int(prev['native_hit']),
                            final_delta=int(row['hit']) - int(prev['hit']))
    return dict(both_qualified=len(changes), blocked=sum(dominant.values()), dominant=dict(dominant)), changes


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    prior = read_json(verified(plan['prior_plan']))
    comparison = read_json(verified(plan['prior_comparison']))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (plan['commit'] != commit or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or prior['extension_sha256'] != file_sha256(Path(MSDA.__file__))
            or prior['roadmap_id'] != 'G1-6-9' or comparison['run_id'] != prior['run_id']
            or comparison['plan_sha256'] != plan['prior_plan']['sha256']
            or comparison['commit'] != prior['commit'] or comparison['torch_version'] != str(torch.__version__)
            or any(plan[k] != prior[k] for k in ('manifest', 'fit', 'known_holdout', 'panel_seal'))
            or (plan['roadmap_id'], plan['batch_size'], plan['optimizer_updates'], plan['author_test_evaluations'])
            != ('G1-6-9a', 2, 0, 0)):
        raise ValueError('Mismatched score audit inputs')
    output = cli.output.resolve()
    with FileLock(str(output / 'audit.lock'), timeout=0):
        if (output / 'comparison.json').exists():
            raise ValueError('Endpoint already exists')
        smoke()
        args = training_args(prior, 'control', output, 'cuda')
        configure_run(args)
        panels, _ = sealed_panels(plan, read_json(verified(plan['manifest'])))
        if (args.batch_size, args.num_queries, args.owod_max_detections, args.owod_evaluation['iou_threshold'],
                args.owod_evaluation['ap_mode']) != (2, 100, 50, .5, 'integral'):
            raise ValueError('Changed evaluation contract')
        report = dict(run_id=plan['run_id'], commit=commit, plan_sha256=cli.plan_sha256,
                      batch_size=2, optimizer_updates=0, author_test_evaluations=0,
                      gpu_uuid=plan['gpu_uuid'], torch_version=str(torch.__version__), formal=False)
        write_json(output / 'preflight.json', report)
        rows = {}
        for arm in ARMS:
            spec = plan['sources'][arm]
            expected = comparison[arm]
            path = verified(spec['checkpoint'])
            config = read_json(verified(spec['config']))
            if (spec['checkpoint']['sha256'] != expected['identity']['checkpoint_sha256']
                    or config['g1_6_4_identity']['plan_sha256'] != expected['identity']['plan_sha256']
                    or config['owod_manifest_sha256'] != plan['manifest']['sha256']
                    or (config['batch_size'], config['epochs'], config['seed']) != (2, 10, 42)):
                raise ValueError(f'Changed detector for {arm}')
            model, _ = load_detector(args, path, torch.device('cuda'))
            model.eval()
            teacher = make_ema(model)
            teacher.load_state_dict(load_local_checkpoint(path)['discovery_ema'], strict=True)
            if int(teacher.ema_update_count) != 74480:
                raise ValueError('Different EMA update budget')
            rows[arm], report[arm] = {}, dict(ema_updates=int(teacher.ema_update_count), panels={})
            for label, panel in panels.items():
                archived = read_json(verified(spec['coverage'][label]))
                observe = Observation(teacher)
                metrics, assignments = replay(model, args, label, panel, arm, None, archived,
                                              observe_batch=observe)
                stored = read_json(verified(spec['assignments'][label]))
                metrics['wi_sources'] = {str(k): v for k, v in metrics['wi_sources'].items()}
                reference = {k: v for k, v in expected['panels'][label].items() if k != 'coverage'}
                if metrics != reference or {str(k): v for k, v in assignments.items()} != stored:
                    raise ValueError(f'{arm} {label} replay differs from archive')
                observe.attach(assignments)
                rows[arm][label] = assignments
                report[arm]['panels'][label] = metrics
                write_json(output / arm / f'{label}.json', assignments)
                del observe
            write_json(output / arm / 'endpoint.json', report[arm])
            del model, teacher
        report['paired'] = {}
        for label in panels:
            report['paired'][label], changes = paired_changes(*(rows[arm][label] for arm in ARMS))
            write_json(output / f'{label}-changes.json', changes)
        print('Score factors reconciled', report['paired'], flush=True)
        write_json(output / 'comparison.json', report)


if __name__ == '__main__':
    main()
