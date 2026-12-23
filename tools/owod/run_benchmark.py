#!/usr/bin/env python
"""Run official four-task increments followed by released balanced finetuning."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import (COMPRESSED, FINETUNE_ABLATION, FORMAL, G1_5_FINETUNE_LR,
                                       G1_5_INCREMENT_LR, project_recipe, project_schedule, valid_10plus3_layout)


G1_5_MILESTONES = {
    'm-owodb': (
        dict(known_ap50=.600, u_recall=.237),
        dict(previous_ap50=.557, current_ap50=.335, known_ap50=.441, u_recall=.191),
    ),
    's-owodb': (
        dict(known_ap50=.742, u_recall=.240),
        dict(previous_ap50=.676, current_ap50=.360, known_ap50=.507, u_recall=.230),
    ),
}


def uses_score_gates(recipe, schedule):
    """Keep the formal and historical G1-5 gates. Paired 10+3 runs need all four tasks."""
    return schedule == FORMAL or (recipe == 'g1_5' and schedule == COMPRESSED)


def build_plan(args):
    schedule = project_schedule(args)
    gated_recipe = project_recipe(args)
    panels = getattr(args, 'training_panels', None)
    archived = getattr(args, 'panel_parent', None)
    drop8 = getattr(args, 'panel_task2_drop8_from', None)
    if drop8 and not (panels and archived and args.method == 'discovery'
                      and (args.nproc_per_node, args.batch_size) == (1, 2)
                      and not args.prepare_panel_gnn and not args.prepared_panel_plan_sha256):
        raise ValueError('The Task 2 LR comparison requires a separate single-GPU M panel run')
    if panels:
        from tools.owod.training_panels import DINO, PARENT, SCOPE, panel_files, verified
        if not getattr(args, 'full_10plus3', False) or args.owod_screening or gated_recipe:
            raise ValueError('Training-source panels require the separate 10+3 schedule')
        manifest, _ = panel_files(args.manifest, panels, 0)
        reuse = manifest['protocol'] == 'm-owodb' and args.method == 'discovery'
        if bool(archived) != reuse:
            raise ValueError('Only M discovery must start from the archived G1-6-11 endpoint')
        if reuse and not args.dry_run:
            verified(archived, PARENT)
        verified(args.backbone_weights, DINO)
    else:
        if archived:
            raise ValueError('A diagnostic parent is restricted to the training-panel chain')
        manifest, _ = stage_files(args.manifest, 0)
    screening = getattr(args, 'owod_screening', None)
    shared = getattr(args, 'screen_shared_task1', None)
    shared_gnn = getattr(args, 'screen_shared_gnn', None)
    no_distill = getattr(args, 'screen_no_distill', False)
    task1_only = getattr(args, 'task1_only', False)
    pause_after = getattr(args, 'pause_after_epochs', 0)
    pause_method = getattr(args, 'method', 'control')
    if pause_after < 0 or (pause_after and (
            not task1_only or not (pause_method == 'control' or pause_method.startswith('discovery')))):
        raise ValueError('pause-after-epochs requires full-data control/discovery --task1-only and a nonnegative budget')
    if task1_only and (screening or shared or shared_gnn):
        raise ValueError('task1-only is for fresh full-data Task 1, not screening/shared-parent runs')
    if no_distill and not (screening and shared and shared_gnn and args.method == 'discovery'):
        raise ValueError('screen-no-distill requires shared-parent discovery screening')
    if bool(shared) != bool(shared_gnn) or (shared and not screening):
        raise ValueError('Shared Task 1/GNN inputs require screening and both artifact paths')
    if args.recipe == 'ore-paper':
        if manifest['protocol'] != 'm-owodb':
            raise ValueError('ORE 2021 does not specify S-OWODB')
        if args.finetune_epochs is None:
            raise ValueError('ORE specifies Nex=50 but not a standalone finetuning epoch count. '
                             'Supply --finetune-epochs from your documented author training recipe; '
                             'this launcher will not invent that value.')
        epochs, ft_epochs, lr, ft_lr = 8, args.finetune_epochs, .01, .01
    else:
        epochs, ft_epochs, lr, ft_lr = 50, 20, 2e-4, 2e-5
        if args.finetune_epochs is not None and args.finetune_epochs != 20:
            raise ValueError('OW-DETR Appendix D requires 20 finetuning epochs')
        if not args.backbone_weights:
            raise ValueError('Original OW-DETR recipe requires DINO --backbone-weights')
    if pause_after > epochs:
        raise ValueError('pause-after-epochs exceeds the registered training schedule')
    if manifest['protocol'] == 's-owodb' and not args.backbone_weights:
        raise ValueError('S-OWODB original recipe requires DINO backbone pretraining')
    if args.backbone_weights and not args.backbone_weights.is_file():
        raise FileNotFoundError(args.backbone_weights)
    image_root = resolve_image_root(args.manifest, manifest)
    method = getattr(args, 'method', 'control')
    full_10plus3 = getattr(args, 'full_10plus3', False)
    locked_discovery = bool(gated_recipe) or (full_10plus3 and method == 'discovery')
    layout_ok = not schedule or valid_10plus3_layout(panels, args.nproc_per_node, args.batch_size)
    if full_10plus3 and (method not in ('control', 'discovery')
                  or args.recipe != 'ow-detr-paper' or args.finetune_epochs is not None
                  or task1_only or screening or args.seed != 42 or not layout_ok
                  or getattr(args, 'control_lr_scale', 1.) != 1.):
        raise ValueError('10+3 requires the registered four-task discovery or control budget and GPU layout')
    protected_refill = getattr(args, 'task2_protected_refill', False)
    refill_same_class_overlap = getattr(args, 'task2_refill_same_class_overlap', False)
    if refill_same_class_overlap and not protected_refill:
        raise ValueError('Same-class overlap requires --task2-protected-refill')
    if protected_refill and (
            method != 'discovery' or args.recipe != 'ow-detr-paper' or task1_only
            or getattr(args, 'discovery_scoring', 'hierarchical') != 'focal'):
        raise ValueError('Protected refill requires Task 2 finetune with --method discovery and focal scoring')
    instance_mode = getattr(args, 'instance_mode', 'legacy')
    if instance_mode != 'legacy' and method != 'discovery':
        raise ValueError('Instance transfer requires --method discovery')
    control_lr_scale = getattr(args, 'control_lr_scale', 1.)
    if not math.isfinite(control_lr_scale) or not 0 < control_lr_scale <= 1:
        raise ValueError('control-lr-scale must be finite and in (0, 1]')
    if control_lr_scale != 1.:
        if (method != 'control' or not task1_only or screening or shared or shared_gnn
                or args.recipe != 'ow-detr-paper' or manifest['protocol'] != 'm-owodb'):
            raise ValueError('control-lr-scale requires a full-data M-OWODB control --task1-only diagnostic')
        lr *= control_lr_scale
    discovery_lr_scale = getattr(args, 'discovery_lr_scale', 1.)
    if not math.isfinite(discovery_lr_scale) or not 0 < discovery_lr_scale <= 1:
        raise ValueError('discovery-lr-scale must be finite and in (0, 1]')
    if discovery_lr_scale != 1.:
        if (not method.startswith('discovery') or screening or shared or shared_gnn
                or args.recipe != 'ow-detr-paper' or manifest['protocol'] != 'm-owodb'):
            raise ValueError('discovery-lr-scale requires full-data M-OWODB discovery with the OW-DETR schedule')
        lr *= discovery_lr_scale
        ft_lr *= discovery_lr_scale
    risk_mode = getattr(args, 'graph_risk_mode', 'learned')
    compute = getattr(args, 'graph_adapter_compute', 'loop')
    if risk_mode not in ('learned', 'disabled') or compute not in ('loop', 'batched'):
        raise ValueError('Invalid graph risk or adapter compute mode')
    if method == 'control' and (risk_mode != 'learned' or compute != 'loop'):
        raise ValueError('Graph runtime/ablation options require graph-routed adapters')
    if risk_mode == 'disabled' and shared:
        raise ValueError('Disabled risk requires an independent task chain, not a shared GNN parent')
    risk_beta = 0. if risk_mode == 'disabled' else getattr(args, 'graph_risk_beta', 2.)
    ramp_epochs = getattr(args, 'discovery_pseudo_ramp_epochs', 0)
    disable_ft_pseudo = getattr(args, 'disable_finetune_pseudo_unknown', False)
    if disable_ft_pseudo and not method.startswith('discovery'):
        raise ValueError('--disable-finetune-pseudo-unknown requires a discovery method')
    objectness_loss = getattr(args, 'discovery_objectness_loss', 'balanced-bce')
    pseudo_normalization = getattr(args, 'discovery_pseudo_normalization', 'weight-sum')
    known_rank_coef = getattr(args, 'discovery_known_rank_coef', 0.)
    feature_grad_scale = getattr(args, 'discovery_feature_grad_scale', 1.)
    background_negative = getattr(args, 'discovery_background_negative', False)
    initialization_audit = getattr(args, 'initialization_audit', '')
    if locked_discovery:
        if (method != 'discovery' or args.recipe != 'ow-detr-paper' or instance_mode != 'matched'
                or getattr(args, 'discovery_scoring', 'hierarchical') != 'focal'
                or task1_only or screening or protected_refill or args.finetune_epochs is not None
                or discovery_lr_scale != 1. or known_rank_coef or background_negative or ramp_epochs
                or feature_grad_scale != 1. or objectness_loss != 'balanced-bce' or pseudo_normalization != 'weight-sum'
                or getattr(args, 'graph_localization', 'frozen') != 'frozen' or risk_mode != 'learned'
                or args.seed != 42 or not layout_ok):
            raise ValueError('Expected the complete matched focal discovery chain, seed 42 and registered GPU layout')
    if schedule:
        epochs, ft_epochs = schedule
        lr, ft_lr = G1_5_INCREMENT_LR[0], G1_5_FINETUNE_LR[0]
    if background_negative and not method.startswith('discovery'):
        raise ValueError('Discovery background negatives require discovery')
    if initialization_audit and not (task1_only and pause_after and method.startswith('discovery')):
        raise ValueError('Initialization audit requires bounded discovery --task1-only')
    if (not math.isfinite(known_rank_coef) or known_rank_coef < 0
            or not math.isfinite(feature_grad_scale) or not 0 <= feature_grad_scale <= 1):
        raise ValueError('Invalid discovery stability configuration: rank coefficient >= 0, gradient scale in [0, 1]')
    if (known_rank_coef > 0 or feature_grad_scale != 1.) and not method.startswith('discovery'):
        raise ValueError('Discovery stability options require a discovery method')
    if objectness_loss not in ('balanced-bce', 'focal') or pseudo_normalization not in ('weight-sum', 'count'):
        raise ValueError('Invalid discovery loss configuration')
    if (objectness_loss != 'balanced-bce' or pseudo_normalization != 'weight-sum') and not method.startswith('discovery'):
        raise ValueError('Discovery loss options require a discovery method')
    if ramp_epochs < 0 or (ramp_epochs and not method.startswith('discovery')):
        raise ValueError('discovery-pseudo-ramp-epochs must be nonnegative and requires a discovery method')
    if screening:
        from tools.owod.screening_data import screening_files
        screening_files(args.manifest, screening, 0)
        screening_files(args.manifest, screening, 1)
        if args.recipe != 'ow-detr-paper' or method != 'discovery':
            raise ValueError('Screening supports the paired discovery variants only')
        epochs, ft_epochs = args.screen_increment_epochs, args.screen_finetune_epochs
        if epochs < 2 or ft_epochs < 1 or args.screen_eval_interval < 1:
            raise ValueError('Screening requires >=2 increment epochs, >=1 finetune epoch/eval interval')
    shared_identity = None
    if shared:
        from tools.owod.shared_task1 import validate_inputs
        shared_identity = validate_inputs(args.manifest, screening, shared, shared_gnn,
                                          args.backbone_weights, args.seed)
    runs, previous = [], archived or shared
    stages = (range(1, 4) if archived else range(1) if task1_only else
              range(1, 2) if shared else range(2 if screening else 4))
    if drop8:
        stages = (1,)
    for stage in stages:
        gnn_checkpoint = None
        if drop8:
            gnn_checkpoint = Path(drop8[0]).resolve().parent / 'gnn' / 'stage_0' / 'gnn_stage0.pt'
        elif shared:
            gnn_checkpoint = shared_gnn
        elif method != 'control' and stage > 0 and risk_mode == 'learned':
            calibration_dir = args.output_dir / manifest['protocol'] / f'seed_{args.seed}' / 'gnn' / f'stage_{stage - 1}'
            gnn_checkpoint = calibration_dir / f'gnn_stage{stage - 1}.pt'
            runs.append({'kind': 'calibration', 'stage': stage - 1, 'phase': 'calibration',
                         'output_dir': str(calibration_dir), 'command': [
                             sys.executable, str(ROOT / 'tools/owod/calibrate_interference_gnn.py'),
                             '--manifest', str(args.manifest), '--stage', str(stage - 1),
                             '--checkpoint', str(previous), '--output-dir', str(calibration_dir),
                             '--seed', str(args.seed), '--num_workers', str(args.num_workers),
                             '--last-decoder-layers', str(args.graph_adapter_last_n),
                             '--probe-rank', str(args.graph_adapter_rank)]})
            if screening:
                runs[-1]['command'] += ['--owod-screening', str(screening)]
            if panels:
                runs[-1]['command'] += ['--training-panels', *panels]
        if panels:
            _, files = panel_files(args.manifest, panels, stage)
        else:
            _, files = stage_files(args.manifest, stage)
        for key in (files if panels else ('increment_train', 'train', 'full_val')):
            if panels and args.dry_run:
                # The local planning checkout uses the verified server image inventory.
                continue
            payload = read_json(files[key])
            missing = [image['file_name'] for image in payload['images']
                       if not (image_root / image['file_name']).is_file()]
            if missing:
                raise FileNotFoundError(f'{key}: {len(missing)} images missing; examples={missing[:5]}')
        for phase in (['increment'] if stage == 0 else ['increment', 'finetune']):
            directory = args.output_dir / manifest['protocol'] / f'seed_{args.seed}' / f'stage_{stage}' / phase
            n_epochs = epochs if phase == 'increment' else ft_epochs
            n_lr = lr if phase == 'increment' else ft_lr
            eval_interval = n_epochs if schedule else 1
            command = [sys.executable]
            if args.nproc_per_node > 1:
                command += ['-m', 'torch.distributed.run', '--standalone',
                            '--nproc_per_node', str(args.nproc_per_node)]
            command += [str(ROOT / 'main.py'), '--coco_path', str(image_root),
                        '--owod-manifest', str(args.manifest), '--owod-stage', str(stage),
                        '--owod-phase', phase, '--output_dir', str(directory),
                        '--owod-recipe', args.recipe,
                        '--num_classes', '91', '--backbone', 'resnet50',
                        '--num_queries', '100', '--dim_feedforward', '1024',
                        '--epochs', str(n_epochs), '--lr', str(n_lr),
                        '--batch_size', str(args.batch_size), '--num_workers', str(args.num_workers),
                        '--seed', str(args.seed), '--lr_drop', '8' if drop8 and phase == 'increment' else str(max(1, n_epochs)),
                        '--eval_interval', str(eval_interval)]
            if getattr(args, 'activation_checkpointing', False):
                command += ['--activation-checkpointing']
            if screening:
                command += ['--owod-screening', str(screening)]
                command[command.index('--eval_interval') + 1] = str(args.screen_eval_interval)
            if shared:
                command += ['--screen-branch-checkpoint', str(shared)]
            if args.recipe == 'ore-paper':
                if args.batch_size * args.nproc_per_node != 8:
                    raise ValueError('ORE Appendix F requires effective batch size 8')
                command += ['--sgd', '--lr_backbone', str(n_lr)]
            else:
                backbone_lr = n_lr / 10
                if schedule:
                    backbone_lr = (G1_5_INCREMENT_LR if phase == 'increment' else G1_5_FINETUNE_LR)[1]
                command += ['--weight_decay', '0.0001', '--lr_backbone', str(backbone_lr)]
            if args.backbone_weights:
                command += ['--backbone-weights', str(args.backbone_weights)]
            if previous:
                command += ['--pretrained', str(previous)]
            if method != 'control':
                localization = getattr(args, 'graph_localization', 'frozen')
                if locked_discovery and stage:
                    localization = 'decoder-bbox'
                command += ['--graph-routed-adapter', '--graph-adapter-rank', str(args.graph_adapter_rank),
                            '--graph-adapter-last-n', str(args.graph_adapter_last_n),
                            '--graph-risk-beta', str(risk_beta),
                            '--graph-route-loss-coef', str(args.graph_route_loss_coef),
                            '--graph-routing', getattr(args, 'graph_routing', 'hard'),
                            '--graph-localization', localization,
                            '--graph-sketch-max-images', str(args.graph_sketch_max_images)]
                if risk_mode != 'learned':
                    command += ['--graph-risk-mode', risk_mode]
                if compute != 'loop':
                    command += ['--graph-adapter-compute', compute]
                if gnn_checkpoint:
                    command += ['--graph-gnn-checkpoint', str(gnn_checkpoint)]
                if stage > 0 and not no_distill:
                    # Hold preservation constant across discovery and its adapter baseline.
                    record = manifest['stages'][stage]
                    old = [c for c in manifest['category_order_source_ids']
                           if c in set(record['active_classes']) - set(record['classes'])]
                    teacher_classes = record['classes'] if locked_discovery and phase == 'finetune' else old
                    command += ['--old-class-distillation', '--distill-old-class-ids', *map(str, teacher_classes)]
            if full_10plus3:
                command += ['--full-10plus3']
                if drop8:
                    command += ['--panel-task2-drop8']
                if panels:
                    command += ['--training-panels', *panels]
            elif gated_recipe:
                command += ['--' + gated_recipe.replace('_', '-')]
                if schedule == COMPRESSED:
                    command += ['--compressed-10plus3']
                elif schedule == FINETUNE_ABLATION:
                    command += ['--ablation-50plus3']
            if locked_discovery:
                command += ['--distill-class-coef', '2.0']
            if method.startswith('discovery'):
                if instance_mode != 'legacy':
                    command += ['--instance-mode', instance_mode]
                if no_distill:
                    command += ['--screen-no-distill']
                command += ['--owod-discovery', '--discovery-scoring', getattr(args, 'discovery_scoring', 'hierarchical')]
                if disable_ft_pseudo and phase == 'finetune':
                    command += ['--disable-finetune-pseudo-unknown']
                if protected_refill and stage == 1 and phase == 'finetune':
                    command += ['--task2-protected-refill']
                    if refill_same_class_overlap:
                        command += ['--task2-refill-same-class-overlap']
                # Keep legacy v5 command lists identical, including resume plans.
                if ramp_epochs:
                    command += ['--discovery-pseudo-ramp-epochs', str(ramp_epochs)]
                if objectness_loss != 'balanced-bce':
                    command += ['--discovery-objectness-loss', objectness_loss]
                if pseudo_normalization != 'weight-sum':
                    command += ['--discovery-pseudo-normalization', pseudo_normalization]
                if known_rank_coef:
                    command += ['--discovery-known-rank-coef', str(known_rank_coef)]
                if feature_grad_scale != 1.:
                    command += ['--discovery-feature-grad-scale', str(feature_grad_scale)]
                if background_negative:
                    command += ['--discovery-background-negative']
                if initialization_audit:
                    command += ['--initialization-audit', str(initialization_audit)]
                if method == 'discovery-scratch':
                    command += ['--discovery-no-transfer']
                if method == 'discovery-no-message':
                    command += ['--discovery-no-message']
            runs.append({'stage': stage, 'phase': phase, 'command': command,
                         'output_dir': str(directory), 'epochs': n_epochs})
            previous = directory / 'checkpoint.pth'
    result = {'protocol': manifest['protocol'], 'manifest_sha256': file_sha256(args.manifest),
            'backbone_weights_sha256': file_sha256(args.backbone_weights) if args.backbone_weights else None,
            'recipe': args.recipe, 'recipe_source': ('ORE Appendix F; separate finetuning schedule supplied explicitly'
                                                    if args.recipe == 'ore-paper' else 'OW-DETR Appendix D'),
            'model': ('Open-world discovery and prototype promotion (project method)' if method.startswith('discovery')
                      else 'Graph risk-routed class adapters (project method)' if method == 'graph-adapter'
                      else 'Local Deformable DETR control (not an ORE/OW-DETR method reproduction)'),
            'runs': runs}
    if screening:
        result.update(screening_sha256=file_sha256(screening), paper_comparable=False,
                      schedule_source='User-authorized diagnostic budget; not paper training schedule')
    if shared_identity:
        result['shared_task1'] = shared_identity
    if task1_only:
        result['scope'] = 'full-data Task 1 only; no automatic Task 2 transition'
    if control_lr_scale != 1.:
        result['recipe_source'] = ('OW-DETR Appendix D schedule; project control learning-rate diagnostic '
                                   f'(scale={control_lr_scale}); not the original optimization recipe')
        result['control_optimization'] = {
            'lr_scale': control_lr_scale,
            'purpose': 'Single-factor optimizer stability diagnostic; not the original paper learning rate',
        }
    if discovery_lr_scale != 1.:
        result['recipe_source'] = ('OW-DETR Appendix D schedule; project discovery learning-rate adaptation '
                                   f'(scale={discovery_lr_scale}); not the original optimization recipe')
        result['discovery_optimization'] = {
            'lr_scale': discovery_lr_scale,
            'increment_lr': lr,
            'finetune_lr': ft_lr,
            'purpose': 'Optimizer stability adaptation from the M control; full discovery effects unverified',
        }
    if risk_mode == 'disabled':
        result['interference_controller'] = 'disabled_no_interference_controller'
    if full_10plus3:
        result.update(recipe_source='Full author data, user-selected 10+3 schedule', paper_schedule=False,
                      full_10plus3=dict(method=method, task1='G1-6-11' if locked_discovery else 'control',
                                        later='G1-5' if locked_discovery else 'control', effective_batch_size=2,
                                        seed=args.seed, increment_epochs=epochs, finetune_epochs=ft_epochs,
                                        stop_on_score=False))
    elif gated_recipe:
        purpose = {FORMAL: 'formal', COMPRESSED: 'compressed', FINETUNE_ABLATION: 'balanced-finetune ablation'}
        name = gated_recipe.upper().replace('_', '-')
        result.update(recipe_source=f'{name} {purpose[schedule]} {schedule.label} with the project optimizer',
                      paper_schedule=schedule == FORMAL)
        settings = dict(schedule=schedule.label, increment_epochs=epochs, finetune_epochs=ft_epochs,
                        stop_on_score=uses_score_gates(gated_recipe, schedule),
                        world_size=args.nproc_per_node, batch_per_gpu=args.batch_size,
                        effective_batch_size=args.nproc_per_node * args.batch_size,
                        milestone_floors=list(G1_5_MILESTONES[manifest['protocol']]))
        if gated_recipe == 'g1_6_11':
            settings.update(task1='G1-6-11', later='G1-5', seed=args.seed)
        else:
            settings['source'] = 'G1-4c-inc-distill'
        result[gated_recipe] = settings
    if panels:
        result.update(**SCOPE, recipe_source='Training-source panels, 10+3, no author evaluation',
                      panel_sha256=panels[1], panel_parent_sha256=PARENT if archived else None,
                      epochs_to_train=sum(r.get('epochs', 0) for r in runs))
        if archived:
            result['task1_reused'] = dict(checkpoint=str(archived), epoch=10, steps=74480,
                                          known_images=1655, known_ap50=0.656207946606567,
                                          u_recall=936/2622, reference128_u_recall=103/329,
                                          training='1x2 parent to 2x1 DDP. Sampling and reduction differ.')
        if args.nproc_per_node == 1:
            result['panel_layout'] = dict(world_size=1, batch_per_gpu=2, drop_last=True)
            if archived:
                result['task1_reused']['training'] = '1x2 parent to 1x2 training. New optimizer each phase.'
        if getattr(args, 'prepared_panel_plan_sha256', None):
            result['prepared_panel_plan_sha256'] = args.prepared_panel_plan_sha256
        if drop8:
            result['task2_comparison'] = dict(reference_plan=str(Path(drop8[0]).resolve()),
                                              reference_sha256=drop8[1], increment_lr_drop=8,
                                              finetune_lr_drop=3, reused_stage0_gnn=str(gnn_checkpoint))
    return result


def g1_5_milestone(root, run, floors, recipe='g1_5'):
    """Apply the original G1-5 thresholds to either gated recipe."""
    name = recipe.upper().replace('_', '-')
    directory = Path(run['output_dir'])
    completed = read_json(directory / 'training_complete.json')
    expected_epoch = run['epochs'] - 1
    if completed.get('last_epoch') != expected_epoch or not (directory / 'checkpoint.pth').is_file():
        raise ValueError(f'{name} Task {run["stage"] + 1} has no verified endpoint')
    rows = (json.loads(line) for line in (directory / 'metrics.jsonl').read_text(encoding='utf-8').splitlines())
    endpoint = next((row for row in rows if row.get('epoch') == expected_epoch
                     and all(f'test_owod_{key}' in row for key in floors)), None)
    if endpoint is None:
        raise ValueError(f'No author metrics at the {name} endpoint in {directory}')
    values = {key: endpoint[f'test_owod_{key}'] for key in floors}
    passed = all(math.isfinite(value) and value > floors[key] for key, value in values.items())
    report = dict(task=run['stage'] + 1, phase=run['phase'], epoch=expected_epoch,
                  metrics=values, floors=floors, passed=passed)
    write_json(root / f'{recipe}_milestone_task_{report["task"]}.json', report)
    print(f'{name} author endpoint: {json.dumps(report)}', flush=True)
    return passed


def record_full_endpoint(root, run, protocol, schedule=COMPRESSED):
    """Validate phase completion and record scores without gating the next task."""
    directory = Path(run['output_dir'])
    stage = run['stage']
    epoch = run['epochs'] - 1
    marker = read_json(directory / 'training_complete.json')
    if marker.get('last_epoch') != epoch or not (directory / 'checkpoint.pth').is_file():
        raise ValueError(f'Incomplete {schedule.label} phase: {directory}')
    keys = ['current_ap50', 'known_ap50']
    if stage:
        keys.append('previous_ap50')
    if stage < 3:
        keys += ['u_recall', 'unknown_precision', 'unknown_predictions', 'unknown_gt', 'wi', 'a_ose', 'h_score']
    rows = (json.loads(line) for line in reversed((directory / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()))
    row = next((r for r in rows if r.get('epoch') == epoch and 'test_owod_known_ap50' in r), None)
    if not row or any(not math.isfinite(row.get('test_owod_' + key, math.nan)) for key in keys):
        raise ValueError(f'Missing or non-finite author metrics: {directory}')
    metrics = {key: row['test_owod_' + key] for key in keys}
    final = stage == 0 or run['phase'] == 'finetune'
    floors = G1_5_MILESTONES[protocol][stage] if final and stage < 2 else {}
    report = dict(task=stage + 1, phase=run['phase'], epoch=epoch, task_endpoint=final,
                  metrics=metrics, floors=floors, missed=[k for k, v in floors.items() if metrics[k] <= v],
                  checkpoint_sha256=file_sha256(directory / 'checkpoint.pth'))
    report_path = directory / 'endpoint.json'
    if report_path.exists() and read_json(report_path) != report:
        raise ValueError(f'Changed completed phase: {directory}')
    write_json(report_path, report)
    print(f'Full {schedule.label} endpoint: {json.dumps(report)}', flush=True)


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--training-panels', nargs=2, metavar=('SEAL', 'SHA256'))
    parser.add_argument('--panel-task2-drop8-from', nargs=2, metavar=('PLAN', 'SHA256'),
                        help='Run M Task 2 only, reusing the original stage 0 GNN and dropping LR after epoch 8.')
    parser.add_argument('--panel-parent', help='Verified archived M discovery Task 1 checkpoint')
    parser.add_argument('--prepare-panel-gnn', action='store_true',
                        help='Stop after single-device M panel calibration. Resume the same plan for training.')
    parser.add_argument('--prepared-panel-plan-sha256',
                        help='Use an already verified M stage 0 calibration before starting single-GPU training')
    parser.add_argument('--task1-only', action='store_true',
                        help='Train only full-data Task 1 and stop before any increment/calibration')
    parser.add_argument('--pause-after-epochs', type=int, default=0,
                        help='Pause control/discovery --task1-only at this completed epoch count without changing its plan')
    parser.add_argument('--owod-screening', type=Path)
    parser.add_argument('--screen-shared-task1', type=Path)
    parser.add_argument('--screen-shared-gnn', type=Path)
    parser.add_argument('--screen-no-distill', action='store_true')
    parser.add_argument('--screen-increment-epochs', type=int, default=8)
    parser.add_argument('--screen-finetune-epochs', type=int, default=4)
    parser.add_argument('--screen-eval-interval', type=int, default=4)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--recipe', required=True, choices=('ore-paper', 'ow-detr-paper'))
    parser.add_argument('--finetune-epochs', type=int)
    parser.add_argument('--backbone-weights', type=Path)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--activation-checkpointing', action='store_true')
    parser.add_argument('--nproc-per-node', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpus', default='')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--g1-5', action='store_true', help='G1-5 with Task 1 and 2 gates (default: formal 50+20)')
    parser.add_argument('--g1-6-11', action='store_true',
                        help='G1-6-11 Task 1, G1-5 later phases. Score gates apply only to formal 50+20 (default)')
    parser.add_argument('--compressed-10plus3', action='store_true',
                        help='Use 10+3. G1-6-11 records all four tasks. G1-5 keeps Task 1 and 2 score gates.')
    parser.add_argument('--ablation-50plus3', action='store_true',
                        help='With --g1-5 only: 50+3 finetuning ablation, no score-based stop')
    parser.add_argument('--full-10plus3', action='store_true',
                        help='Compressed 10+3, G1-6-11 Task 1 or matched control, no score-based stop')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--method', choices=('control', 'graph-adapter', 'discovery', 'discovery-scratch',
                                            'discovery-no-message'), default='control')
    parser.add_argument('--control-lr-scale', type=float, default=1.,
                        help='Scale all learning rates for a fresh full-data M Task 1 control diagnostic')
    parser.add_argument('--discovery-lr-scale', type=float, default=1.,
                        help='Scale increment and finetune learning rates for a fresh full-data M discovery chain')
    parser.add_argument('--graph-adapter-rank', type=int, default=8)
    parser.add_argument('--graph-adapter-last-n', type=int, default=2)
    parser.add_argument('--graph-risk-beta', type=float, default=2.0)
    parser.add_argument('--graph-risk-mode', choices=('learned', 'disabled'), default='learned')
    parser.add_argument('--graph-adapter-compute', choices=('loop', 'batched'), default='loop')
    parser.add_argument('--graph-route-loss-coef', type=float, default=1.0)
    parser.add_argument('--graph-routing', choices=('hard', 'soft'), default='hard')
    parser.add_argument('--graph-localization', choices=('frozen', 'bbox-last', 'cross-attn-last'), default='frozen')
    parser.add_argument('--instance-mode', choices=('legacy','matched','off','shuffled'),default='legacy')
    parser.add_argument('--discovery-scoring', choices=('hierarchical', 'focal'), default='hierarchical')
    parser.add_argument('--task2-protected-refill', action='store_true',
                        help='Enable protected unknown refill in Task 2 finetune evaluation')
    parser.add_argument('--task2-refill-same-class-overlap', action='store_true',
                        help='Require a retained same-class box with IoU >= 0.70 before protected refill')
    parser.add_argument('--discovery-pseudo-ramp-epochs', type=int, default=0,
                        help='Experimental v6 pseudo loss ramp after warmup; default 0 keeps v5')
    parser.add_argument('--disable-finetune-pseudo-unknown', action='store_true',
                        help='Disable pseudo-unknown mining only in balanced finetune commands')
    parser.add_argument('--discovery-objectness-loss', choices=('balanced-bce', 'focal'), default='balanced-bce')
    parser.add_argument('--discovery-pseudo-normalization', choices=('weight-sum', 'count'), default='weight-sum')
    parser.add_argument('--discovery-known-rank-coef', type=float, default=0.)
    parser.add_argument('--discovery-feature-grad-scale', type=float, default=1.)
    parser.add_argument('--discovery-background-negative', action='store_true')
    parser.add_argument('--initialization-audit', default='')
    parser.add_argument('--graph-sketch-max-images', type=int, default=12)
    parser.add_argument('--profile-runtime-steps', type=int, default=0,
                        help='Record a bounded trace in each first executed epoch without changing the plan')
    parser.add_argument('--profile-runtime-warmup', type=int, default=20)
    return parser


def main(argv=None):
    parser = get_args_parser()
    args = parser.parse_args(argv)
    if args.prepare_panel_gnn and not (args.training_panels and args.panel_parent):
        raise ValueError('Separate calibration is restricted to the archived M panel parent')
    if args.prepared_panel_plan_sha256 and not (
            args.training_panels and args.panel_parent and not args.prepare_panel_gnn
            and (args.nproc_per_node, args.batch_size) == (1, 2)):
        raise ValueError('A prepared two-rank plan can only supply M stage 0 to a fresh 1x2 panel chain')
    if args.nproc_per_node < 1 or args.batch_size < 1 or (args.finetune_epochs is not None and args.finetune_epochs < 1):
        raise ValueError('Process count, batch size and finetuning epochs must be positive')
    if args.profile_runtime_steps < 0 or args.profile_runtime_warmup < 0:
        raise ValueError('Runtime profile steps and warmup must be nonnegative')
    args.manifest = args.manifest.resolve()
    if args.training_panels:
        args.training_panels[0] = str(Path(args.training_panels[0]).resolve())
    if args.owod_screening:
        args.owod_screening = args.owod_screening.resolve()
    for field in ('screen_shared_task1', 'screen_shared_gnn'):
        if getattr(args, field):
            setattr(args, field, getattr(args, field).resolve())
    args.output_dir = args.output_dir.resolve()
    if args.backbone_weights:
        args.backbone_weights = args.backbone_weights.resolve()
    plan = build_plan(args)
    gated_recipe = project_recipe(args)
    stop_on_score = bool(gated_recipe and plan[gated_recipe]['stop_on_score'])
    root = args.output_dir / plan['protocol'] / f'seed_{args.seed}'
    plan_path = root / 'benchmark_plan.json'
    if args.panel_task2_drop8_from:
        from tools.owod.training_panels import verify_task2_reference
        verify_task2_reference(plan, args)
    if args.prepared_panel_plan_sha256:
        from tools.owod.training_panels import verify_prepared_calibration
        prior = argparse.Namespace(**vars(args))
        prior.nproc_per_node, prior.batch_size = 2, 1
        prior.prepared_panel_plan_sha256 = None
        prior.dry_run = True
        verify_prepared_calibration(plan_path, build_plan(prior), plan, args)
        plan_path = root / 'benchmark_plan_1x2.json'
    elif args.training_panels and (root / 'benchmark_plan_1x2.json').exists():
        raise ValueError('The calibrated chain is already bound to its single-GPU training plan')
    if args.dry_run:
        for run in plan['runs']:
            command = list(run['command'])
            if args.pause_after_epochs and run.get('kind') != 'calibration':
                command += ['--pause-after-epochs', str(args.pause_after_epochs)]
            if args.profile_runtime_steps and run.get('kind') != 'calibration':
                command += ['--profile-runtime-steps', str(args.profile_runtime_steps),
                            '--profile-runtime-warmup', str(args.profile_runtime_warmup)]
            print(shlex.join(command))
        return 0
    if plan_path.is_file():
        if not args.resume or read_json(plan_path) != plan:
            raise ValueError('Output already has a plan; resume only with unchanged input and settings')
    elif not args.prepared_panel_plan_sha256 and root.exists() and any(root.iterdir()):
        raise ValueError('Use a clean output directory')
    root.mkdir(parents=True, exist_ok=True)
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'models/ops') + os.pathsep + str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    if args.gpus:
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        env['CUDA_VISIBLE_DEVICES'] = args.gpus
    for run in plan['runs']:
        directory = Path(run['output_dir'])
        if run.get('kind') == 'calibration':
            if args.prepared_panel_plan_sha256 and run['stage'] == 0:
                print(f'Verified prepared panel calibration: {directory}', flush=True)
                continue
            receipt = directory / 'panel_calibration.json'
            if args.training_panels and args.resume and receipt.is_file():
                from tools.owod.training_panels import calibration_record
                if read_json(receipt) != calibration_record(run, plan_path, args):
                    raise ValueError('Panel calibration no longer matches this plan')
                print(f'Verified completed panel calibration: {directory}', flush=True)
                if args.prepare_panel_gnn:
                    return 0
                continue
            result = subprocess.run(run['command'], cwd=ROOT, env=env)
            if result.returncode:
                return result.returncode
            if args.training_panels:
                from tools.owod.training_panels import calibration_record, write_once
                write_once(receipt, calibration_record(run, plan_path, args))
                if args.prepare_panel_gnn:
                    return 0
            continue
        marker = directory / 'training_complete.json'
        command = list(run['command'])
        stage = run['stage']
        milestone = stop_on_score and (stage, run['phase']) in ((0, 'increment'), (1, 'finetune'))
        if args.resume and marker.is_file():
            if read_json(marker).get('last_epoch') != run['epochs'] - 1 or not (directory / 'checkpoint.pth').is_file():
                raise ValueError(f'Invalid completion marker: {marker}')
        else:
            if args.resume and (directory / 'checkpoint.pth').is_file():
                command += ['--resume', str(directory / 'checkpoint.pth')]
            if args.pause_after_epochs:
                command += ['--pause-after-epochs', str(args.pause_after_epochs)]
            if args.profile_runtime_steps:
                command += ['--profile-runtime-steps', str(args.profile_runtime_steps),
                            '--profile-runtime-warmup', str(args.profile_runtime_warmup)]
            result = subprocess.run(command, cwd=ROOT, env=env)
            if result.returncode:
                return result.returncode
        if args.training_panels:
            command = [sys.executable, '-m', 'tools.owod.panel_endpoint', '--directory', str(directory),
                       '--training-panels', *args.training_panels, '--stage', str(stage),
                       '--phase', run['phase'], '--protocol', plan['protocol']]
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        elif args.full_10plus3 or (gated_recipe and not stop_on_score):
            record_full_endpoint(root, run, plan['protocol'], project_schedule(args))
        if milestone and not g1_5_milestone(root, run, plan[gated_recipe]['milestone_floors'][stage], gated_recipe):
            write_json(root / f'{gated_recipe}_stopped.json',
                       dict(task=stage + 1, reason='author_endpoint_below_milestone'))
            return 12
    if gated_recipe or args.full_10plus3:
        calibrations = sum(r.get('kind') == 'calibration' for r in plan['runs'])
        report = dict(protocol=plan['protocol'], phases=len(plan['runs'])-calibrations, calibrations=calibrations,
                      plan_sha256=file_sha256(plan_path))
        if gated_recipe:
            report.update(schedule=plan[gated_recipe]['schedule'], paper_schedule=plan['paper_schedule'])
            if gated_recipe == 'g1_6_11':
                report.update(task1='G1-6-11', later='G1-5')
        if args.training_panels:
            from tools.owod.training_panels import SCOPE
            report.update(**SCOPE, panel_sha256=plan['panel_sha256'], task1_reused=plan.get('task1_reused'),
                          epochs_trained=plan['epochs_to_train'])
            if 'task2_comparison' in plan:
                report.update(task2_comparison=plan['task2_comparison'], tasks_trained=[2])
        write_json(root / 'benchmark_complete.json', report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
