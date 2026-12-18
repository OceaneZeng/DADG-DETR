"""Score fixed G1-4c checkpoints once on the locked Task 2 holdout."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import load_local_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.diagnostics.run_task2_masked_pair import CANDIDATE, FROZEN, GATES, gate_result, measure, registered_cohort
from tools.owod.screening_data import verified_fit_path


def round3_endpoint(reference, command, checkpoint_ref):
    checkpoint = verified_fit_path(checkpoint_ref)
    if checkpoint != reference.parent / 'finetune' / 'checkpoint0002.pth':
        raise ValueError('Expected the archived rank-zero third-round checkpoint')
    saved = load_local_checkpoint(checkpoint)
    cfg = saved['args']
    source = command.index('--owod-fit-diagnostic') + 2
    if (saved['epoch'], cfg.owod_phase, cfg.owod_stage, cfg.discovery_known_rank_coef, cfg.distill_class_coef,
            cfg.skip_eval, cfg.owod_fit_diagnostic_sha256) != (2, 'finetune', 1, 0., 2., True, command[source]):
        raise ValueError('The checkpoint is from a different finetune arm or round')
    return dict(checkpoint=str(checkpoint), sha256=checkpoint_ref['sha256'], epoch=2)


def rank_zero_round3(plan):
    reference = Path(verified_fit_path(plan['rank_zero_comparison']))
    report = read_json(reference)
    if (report['status'], report['known_rank_coef'], report['plan_sha256']) != (
            'complete', 0., plan['rank_zero_plan_sha256']):
        raise ValueError('Expected the archived rank-zero comparison')
    endpoint = round3_endpoint(reference, report['command'], plan['checkpoint'])
    return endpoint, report['rows'][CANDIDATE]


def increment_ablation_round3(plan, holdout):
    endpoints, final_rows = {}, {}
    frozen = None
    for arm in ('G1-4c-inc-distill', 'G1-4c-inc-loc-distill'):
        source = plan['arms'][arm]
        reference = Path(verified_fit_path(source['comparison']))
        report = read_json(reference)
        if (report['roadmap_id'], report['status'], report['holdout'], report['formal'],
                report['author_test_evaluations']) != (arm, 'complete', holdout, False, 0):
            raise ValueError(f'{arm} must be the archived comparison on the sealed holdout')
        if frozen is None:
            frozen = report['rows'][FROZEN]
        if report['rows'][FROZEN] != frozen:
            raise ValueError('Both comparisons must use the same frozen endpoint')
        endpoints[arm] = round3_endpoint(reference, report['finetune_command'], source['checkpoint'])
        final_rows[arm] = report['rows'][CANDIDATE]
    return endpoints, frozen, final_rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()

    plan = read_json(verified_fit_path({'path': args.plan, 'sha256': args.plan_sha256}))
    original = read_json(verified_fit_path(plan['same_parent_plan']))
    if (original['roadmap_id'], original['protocol'], original['comparison_design'], original['formal'],
            original['author_test_evaluations']) != ('G1-4c', 'm-owodb', 'same_parent', False, 0):
        raise ValueError('Expected the archived same-parent G1-4c plan')
    mode = plan.get('replay_mode', 'same_parent_increments')
    passes = {'same_parent_increments': 2, 'rank_zero_round3': 1, 'increment_ablation_round3': 2}.get(mode)
    if passes is None or (plan['optimizer_updates'], plan['author_test_evaluations'],
                          plan['expected_forwards']) != (0, 0, passes * 384):
        raise ValueError('Use the fixed replay budget on 384 images')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified CUDA extension in the shared repository root')

    cohort, holdout, _ = registered_cohort(original)
    panel = verified_fit_path(holdout)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    previous = manifest['stages'][0]['classes']
    current = cohort['training_class_mask']['visible_current']
    endpoints = {}
    if mode == 'rank_zero_round3':
        endpoints[mode], rank_zero_final = rank_zero_round3(plan)
    elif mode == 'increment_ablation_round3':
        endpoints, frozen, final_rows = increment_ablation_round3(plan, holdout)
    else:
        for arm in (FROZEN, CANDIDATE):
            phase = plan['increments'][arm]
            checkpoint = verified_fit_path(phase['checkpoint'])
            marker = verified_fit_path(phase['completion'])
            if checkpoint.parent != marker.parent or read_json(marker)['last_epoch'] != 9:
                raise ValueError(f'{arm} must be the fixed Task 2 increment endpoint')
            endpoints[arm] = dict(checkpoint=str(checkpoint), sha256=phase['checkpoint']['sha256'], epoch=9)
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                      'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, formal=False,
                    optimizer_updates=0, author_test_evaluations=0, holdout=holdout, endpoints=endpoints,
                    selection_view='native_representative_refill', replay_mode=mode)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    preflight = output / 'preflight.json'
    with FileLock(str(output / 'run.lock'), timeout=0):
        if args.preflight:
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('The replay differs from the CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images'] or len(dataset) != 384:
            raise ValueError('Task 2 holdout loader lost images')
        specification = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask',
                             duplicate_test_entries=0,
                             image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']])
        rows = {}
        for arm, endpoint in endpoints.items():
            print(f'Evaluating archived {arm} at epoch {endpoint["epoch"]}', flush=True)
            rows[arm] = measure(endpoint, loader, dataset, specification, previous, current)
            torch.cuda.empty_cache()
        if mode == 'increment_ablation_round3':
            view = identity['selection_view']
            gates = {arm: gate_result(frozen['views'][view]['metrics'], row['views'][view]['metrics'],
                                      GATES['m-owodb'], check_competence=True) for arm, row in rows.items()}
            pin(output / 'comparison.json', dict(identity, status='complete', forwards=passes * len(dataset),
                                                 rows=rows, frozen=frozen, fourth_round=final_rows, gates=gates,
                                                 passed=any(gate['passed'] for gate in gates.values())))
            return
        if mode == 'rank_zero_round3':
            comparison_key, control, tested = 'delta_vs_rank_zero_final', rank_zero_final, rows[mode]
        else:
            comparison_key, control, tested = 'increment_delta', rows[FROZEN], rows[CANDIDATE]
        delta = {view: {key: value - control['views'][view]['metrics'][key]
                        for key, value in row['metrics'].items()}
                 for view, row in tested['views'].items()}
        pin(output / 'comparison.json', dict(identity, status='complete', forwards=passes * len(dataset),
                                             rows=rows, **{comparison_key: delta}))


if __name__ == '__main__':
    main()
