"""Train a registered G1-4c increment ablation on sealed M Task 2 inputs."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import get_args_parser, load_local_checkpoint
from models.graph_local.gnn import load_gnn_checkpoint
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.graph_adaptation import validate_gnn_metadata
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.replay_m_task2_current_errors import trace
from tools.owod.diagnostics.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.diagnostics.run_m_task2_g1_4c_rank_ablation import comparison_delta
from tools.owod.diagnostics.run_m_task2_score_control import train_phase
from tools.owod.diagnostics.run_task2_masked_pair import CANDIDATE, FROZEN, GATES, gate_result, measure, registered_cohort
from tools.owod.screening_data import verified_fit_path
from tools.owod.strict_setting import configure_run, validate_checkpoint


def branch_command(original, output, phase, fit_plan, parent):
    command = original.copy()
    for flag, value in (('--output_dir', output / phase), ('--instance-cache', output / 'retrieval'),
                        ('--pretrained', parent)):
        command[command.index(flag) + 1] = str(value)
    fit = command.index('--owod-fit-diagnostic') + 1
    command[fit:fit + 2] = [str(fit_plan), file_sha256(fit_plan)]
    return command


def configured(command):
    args = get_args_parser().parse_args(command)
    configure_run(args)
    if args.paper_comparable_protocol or not args.skip_eval:
        raise ValueError('This comparison requires sealed fit-only training')
    validate_checkpoint(args, load_local_checkpoint(args.pretrained))
    return args


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read_json(verified_fit_path(dict(path=args.plan, sha256=args.plan_sha256)))
    roadmap_id = plan['roadmap_id']
    giou_weight = plan.get('increment_current_low_iou_giou_weight', 1.)
    distill_coef = plan.get('increment_distill_class_coef', 4.)
    expected_treatment = {
        'G1-4c-inc-loc': (2., 4.),
        'G1-4c-inc-distill': (1., 2.),
        'G1-4c-inc-loc-distill': (2., 2.),
    }
    if ((plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations']) != ('m-owodb', 2, False, 0)
            or (giou_weight, distill_coef) != expected_treatment.get(roadmap_id)):
        raise ValueError('Expected a registered M Task 2 increment treatment')
    original = read_json(verified_fit_path(plan['same_parent_plan']))
    same_parent = read_json(verified_fit_path(plan['same_parent_comparison']))
    rank_zero = read_json(verified_fit_path(plan['rank_zero_comparison']))
    keys = ('roadmap_id', 'protocol', 'comparison_design', 'formal', 'author_test_evaluations')
    expected = ('G1-4c', 'm-owodb', 'same_parent', False, 0)
    if (tuple(original[key] for key in keys) != expected or tuple(same_parent[key] for key in keys) != expected
            or same_parent['status'] != 'complete' or same_parent['plan_sha256'] != plan['same_parent_plan']['sha256']
            or any(original['parents'][FROZEN][key]['sha256'] != original['parents'][CANDIDATE][key]['sha256']
                   for key in ('checkpoint', 'gnn'))):
        raise ValueError('Expected the archived G1-4c same-parent comparison')
    cohort, holdout, _ = registered_cohort(original)
    if (rank_zero['status'], rank_zero['holdout'], rank_zero['known_rank_coef'],
            rank_zero['reference_comparison'], rank_zero.get('current_positive_weight', 1.)) != (
            'complete', holdout, 0., plan['same_parent_comparison'], 1.):
        raise ValueError('Expected the archived rank-zero finetune on the same holdout')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified shared CUDA extension')
    increment = same_parent['commands'][CANDIDATE]['increment']
    finetune = rank_zero['command']
    fit = increment.index('--owod-fit-diagnostic') + 1
    if increment[fit + 1] != same_parent['arm_plans'][CANDIDATE]:
        raise ValueError('Archived increment command and arm plan differ')
    baseline = read_json(verified_fit_path(dict(path=increment[fit], sha256=increment[fit + 1])))
    parent = original['parents'][CANDIDATE]
    if baseline['parent'] != dict(fresh_formal_parent=parent['checkpoint'], parent_gnn=parent['gnn']):
        raise ValueError('Archived increment did not use the registered checkpoint and GNN')
    if baseline['adaptation']['distill_class_coef'] != 4.:
        raise ValueError('Expected the archived increment distillation coefficient')
    branch = dict(baseline)
    if giou_weight != 1.:
        branch['increment_current_low_iou_giou_weight'] = giou_weight
    if distill_coef != baseline['adaptation']['distill_class_coef']:
        branch['adaptation'] = dict(baseline['adaptation'], distill_class_coef=distill_coef)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    previous = manifest['stages'][0]['classes']
    current = cohort['training_class_mask']['visible_current']
    output = args.output.resolve()
    if args.plan.resolve().parent != output or output == Path(plan['same_parent_plan']['path']).parent:
        raise ValueError('Use a separate registered run directory')
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                      'rev-parse', 'HEAD'], text=True).strip()
    view = 'native_representative_refill'
    with FileLock(str(output / 'run.lock'), timeout=0):
        inc_plan = output / 'increment-plan.json'
        pin(inc_plan, branch)
        inc_command = branch_command(increment, output, 'increment', inc_plan, parent['checkpoint']['path'])
        inc_command[inc_command.index('--distill-class-coef') + 1] = str(distill_coef)
        identity = dict(commit=commit, plan_sha256=args.plan_sha256, roadmap_id=plan['roadmap_id'], protocol='m-owodb',
                        task=2, formal=False, author_test_evaluations=0, holdout=holdout, parent=parent,
                        selection_view=view, increment_command=inc_command, rank_zero_finetune_template=finetune,
                        increment_current_low_iou_giou_weight=giou_weight, increment_distill_class_coef=distill_coef)
        preflight = output / 'preflight.json'
        if args.preflight:
            inc, ft = configured(inc_command), configured(finetune)
            _, metadata = load_gnn_checkpoint(Path(inc.graph_gnn_checkpoint))
            validate_gnn_metadata(metadata, inc, inc.pretrained)
            if (inc.owod_fit_double_increment_current_giou != (giou_weight == 2.)
                    or ft.owod_fit_double_increment_current_giou
                    or inc.distill_old_class_ids != previous or ft.distill_old_class_ids != current
                    or (inc.distill_class_coef, ft.distill_class_coef) != (distill_coef, 2.)
                    or (inc.epochs, ft.epochs, ft.discovery_known_rank_coef) != (10, 4, 0.)):
                raise ValueError('The registered phase settings have changed')
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('The registered training differs from CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        panel = verified_fit_path(holdout)
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images']:
            raise ValueError('Task 2 holdout loader lost images')
        spec = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask', duplicate_test_entries=0,
                    image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']])
        inc_endpoint = train_phase('increment', inc_command, output / 'increment')
        inc_score = output / 'increment' / 'heldout.json'
        if inc_score.is_file():
            increment_row = read_json(inc_score)
        else:
            diagnostics = dict(spec, diagnostic_current_fp_sources=True, diagnostic_unresolved_unknown_overlap=True)
            increment_row = dict(trace(Path(inc_endpoint['checkpoint']), dataset, loader, diagnostics, previous, current),
                                 endpoint=inc_endpoint)
            pin(inc_score, increment_row)
        if increment_row['endpoint'] != inc_endpoint:
            raise ValueError('Increment replay does not match the trained checkpoint')

        ft_plan = output / 'finetune-plan.json'
        pin(ft_plan, dict(branch, masked_finetune_branch=dict(plan=str(inc_plan), plan_sha256=file_sha256(inc_plan),
                                                             checkpoint_sha256=inc_endpoint['sha256'], known_rank_coef=0.)))
        ft_command = branch_command(finetune, output, 'finetune', ft_plan, inc_endpoint['checkpoint'])
        ft = configured(ft_command)
        if ft.owod_fit_double_increment_current_giou or ft.distill_old_class_ids != current:
            raise ValueError('Finetune must retain the archived rank-zero recipe')
        ft_endpoint = train_phase('finetune', ft_command, output / 'finetune')
        ft_score = output / 'finetune' / 'heldout.json'
        tested = read_json(ft_score) if ft_score.is_file() else measure(ft_endpoint, loader, dataset, spec, previous, current)
        if tested['endpoint'] != ft_endpoint:
            raise ValueError('Finetune replay does not match the trained checkpoint')
        pin(ft_score, tested)
        frozen, rank_zero_row = same_parent['rows'][FROZEN], rank_zero['rows'][CANDIDATE]
        gate = gate_result(frozen['views'][view]['metrics'], tested['views'][view]['metrics'],
                           GATES['m-owodb'], check_competence=True)
        pin(output / 'comparison.json', dict(identity, status='complete', finetune_command=ft_command,
                                             increment=increment_row,
                                             rows={FROZEN: frozen, 'known_rank_0': rank_zero_row, CANDIDATE: tested},
                                             delta_vs_rank_zero=comparison_delta(tested, rank_zero_row), **gate))


if __name__ == '__main__':
    main()
