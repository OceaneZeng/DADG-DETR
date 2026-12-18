"""Run a fixed G1-4c balanced-finetune loss-weight comparison."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser, load_local_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.diagnostics.run_task2_masked_pair import CANDIDATE, FROZEN, GATES, gate_result, measure, registered_cohort
from tools.owod.diagnostics.run_m_task2_score_control import train_phase
from tools.owod.screening_data import verified_fit_path
from tools.owod.strict_setting import configure_run, validate_checkpoint


def finetune_command(plan, comparison, output):
    command = comparison['commands'][CANDIDATE]['finetune'].copy()
    fit = command.index('--owod-fit-diagnostic') + 1
    original = dict(path=command[fit], sha256=comparison['arm_plans'][CANDIDATE])
    if command[fit + 1] != original['sha256']:
        raise ValueError('Archived finetune command and original arm plan differ')
    original_plan = read_json(verified_fit_path(original))
    rank = plan['known_rank_coef']
    rank_index = command.index('--discovery-known-rank-coef') + 1
    if (type(rank) not in (float, int) or rank not in (0., .25) or float(command[rank_index]) != 1.
            or original_plan['adaptation']['current_distill_finetune'] is not True):
        raise ValueError('Expected a registered 0 or 0.25 ablation of the archived Current-distillation arm')
    checkpoint = verified_fit_path(plan['candidate_increment']['checkpoint'])
    marker = verified_fit_path(plan['candidate_increment']['completion'])
    rounds = original_plan['optimization']['increment']['rounds']
    if (checkpoint != Path(command[command.index('--pretrained') + 1]).resolve()
            or checkpoint.parent != marker.parent or read_json(marker)['last_epoch'] != rounds - 1):
        raise ValueError('Expected the completed same-parent candidate increment checkpoint')
    branch = dict(original_plan, masked_finetune_branch=dict(plan=original['path'], plan_sha256=original['sha256'],
                  checkpoint_sha256=plan['candidate_increment']['checkpoint']['sha256'], known_rank_coef=rank))
    if plan.get('current_positive_weight', 1.) == 2.:
        branch['masked_finetune_branch']['current_positive_weight'] = 2.
    branch_path = output / 'plan.json'
    pin(branch_path, branch)
    command[fit:fit + 2] = [str(branch_path), file_sha256(branch_path)]
    command[rank_index] = str(rank)
    for flag, path in (('--output_dir', output / 'finetune'), ('--instance-cache', output / 'retrieval')):
        command[command.index(flag) + 1] = str(path)
    return command


def comparison_delta(tested, reference):
    delta = {}
    for name, row in tested['views'].items():
        old = reference['views'][name]
        delta[name] = {key: row[key] - old[key] for key in ('previous_slots', 'current_slots', 'unknown_slots')}
        delta[name].update({key: value - old['metrics'][key] for key, value in row['metrics'].items()})
    return delta


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified_fit_path(dict(path=args.plan, sha256=args.plan_sha256)))
    original = read_json(verified_fit_path(plan['same_parent_plan']))
    comparison = read_json(verified_fit_path(plan['same_parent_comparison']))
    expected = ('G1-4c', 'm-owodb', 'same_parent', False, 0)
    keys = ('roadmap_id', 'protocol', 'comparison_design', 'formal', 'author_test_evaluations')
    if (tuple(original[key] for key in keys) != expected or tuple(comparison[key] for key in keys) != expected
            or comparison['status'] != 'complete' or comparison['plan_sha256'] != plan['same_parent_plan']['sha256']
            or any(original['parents'][FROZEN][key]['sha256'] != original['parents'][CANDIDATE][key]['sha256']
                   for key in ('checkpoint', 'gnn'))):
        raise ValueError('Expected the completed G1-4c M Task 2 same-parent comparison')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified CUDA extension in the shared repository root')
    cohort, holdout, _ = registered_cohort(original)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    current = cohort['training_class_mask']['visible_current']
    view = 'native_representative_refill'
    positive_weight = plan.get('current_positive_weight', 1.)
    rank_zero = None
    if positive_weight == 2. and plan['known_rank_coef'] == 0.:
        rank_zero = read_json(verified_fit_path(plan['rank_zero_comparison']))
        if (rank_zero['known_rank_coef'], rank_zero['status'], rank_zero['holdout'], rank_zero['candidate_increment'],
                rank_zero['reference_comparison'], rank_zero.get('current_positive_weight', 1.)) != (
                0., 'complete', holdout, plan['candidate_increment'], plan['same_parent_comparison'], 1.):
            raise ValueError('The Current-positive arm requires the fixed rank-zero reference')
    elif positive_weight != 1.:
        raise ValueError('Expected Current positive weight 2.0 on rank zero')
    output = args.output.resolve()
    if args.plan.resolve().parent != output or output == Path(plan['same_parent_plan']['path']).resolve().parent:
        raise ValueError('Use a separate output directory with its own input plan')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        command = finetune_command(plan, comparison, output)
        commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                          'rev-parse', 'HEAD'], text=True).strip()
        identity = dict(commit=commit, plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, formal=False,
                        author_test_evaluations=0, selection_view=view, holdout=holdout,
                        known_rank_coef=plan['known_rank_coef'], candidate_increment=plan['candidate_increment'],
                        reference_comparison=plan['same_parent_comparison'], command=command)
        if rank_zero is not None:
            identity.update(current_positive_weight=positive_weight, rank_zero_comparison=plan['rank_zero_comparison'])
        preflight = output / 'preflight.json'
        if args.preflight:
            fit = get_args_parser().parse_args(command)
            configure_run(fit)
            validate_checkpoint(fit, load_local_checkpoint(fit.pretrained))
            if (fit.distill_old_class_ids != current
                    or fit.owod_fit_double_current_positives != (positive_weight == 2.)):
                raise ValueError('Current distillation targets or positive weighting changed')
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('The rank ablation differs from the CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        panel = verified_fit_path(holdout)
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images']:
            raise ValueError('Task 2 holdout loader lost images')
        specification = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask',
                             duplicate_test_entries=0,
                             image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']])
        endpoint = train_phase('finetune', command, output / 'finetune')
        scored = output / 'finetune' / 'heldout.json'
        tested = read_json(scored) if scored.exists() else measure(
            endpoint, loader, dataset, specification, manifest['stages'][0]['classes'], current)
        if tested['endpoint'] != endpoint:
            raise ValueError('Rank ablation heldout report differs from its endpoint')
        pin(scored, tested)
        frozen = comparison['rows'][FROZEN]
        rank_one = comparison['rows'][CANDIDATE]
        gate = gate_result(frozen['views'][view]['metrics'], tested['views'][view]['metrics'],
                           GATES['m-owodb'], check_competence=True)
        rows = {FROZEN: frozen, 'known_rank_1': rank_one, CANDIDATE: tested}
        result = dict(identity, status='complete', rows=rows, delta_vs_rank_one=comparison_delta(tested, rank_one), **gate)
        if rank_zero is not None:
            rows['known_rank_0'] = rank_zero['rows'][CANDIDATE]
            result['delta_vs_rank_zero'] = comparison_delta(tested, rows['known_rank_0'])
        pin(output / 'comparison.json', result)


if __name__ == '__main__':
    main()
