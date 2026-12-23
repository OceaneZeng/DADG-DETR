"""Shared preflight: official task phases, labels, data hashes, and checkpoint lineage."""
from pathlib import Path
import math
from typing import NamedTuple

from tools.owod.protocol import (file_sha256, read_json, resolve_image_root, stage_files,
                                 RETIRED_MESSAGE)

G1_5_INCREMENT_LR = (5e-5, 5e-6)
G1_5_FINETUNE_LR = (1.5e-5, 5e-7)


class EpochSchedule(NamedTuple):
    increment: int
    finetune: int

    def for_phase(self, phase):
        return self.finetune if phase == 'finetune' else self.increment

    @property
    def label(self):
        return f'{self.increment}+{self.finetune}'


FORMAL = EpochSchedule(50, 20)
COMPRESSED = EpochSchedule(10, 3)
FINETUNE_ABLATION = EpochSchedule(50, 3)


def project_recipe(args):
    """Identify the project method independently of the schedule and score gates."""
    if getattr(args, 'g1_6_11', False):
        if getattr(args, 'g1_5', False):
            raise ValueError('Choose either --g1-6-11 or --g1-5')
        return 'g1_6_11'
    if getattr(args, 'g1_5', False):
        return 'g1_5'
    return None


def project_schedule(args):
    """Use the same budget in the launcher, the training phase and checkpoint checks."""
    recipe = project_recipe(args)
    full_10plus3 = getattr(args, 'full_10plus3', False)
    compressed = getattr(args, 'compressed_10plus3', False)
    ablation = getattr(args, 'ablation_50plus3', False)
    if compressed and (not recipe or ablation):
        raise ValueError('--compressed-10plus3 requires --g1-6-11 or --g1-5 without --ablation-50plus3')
    if ablation and recipe != 'g1_5':
        raise ValueError('--ablation-50plus3 requires --g1-5')
    if full_10plus3 and recipe:
        raise ValueError('--full-10plus3 is a separate ungated plan')
    if full_10plus3 or compressed:
        return COMPRESSED
    if recipe:
        return FINETUNE_ABLATION if ablation else FORMAL
    return None


def valid_10plus3_layout(panels, world_size, batch_size):
    """The training-source comparison also permits one GPU with a full batch of two."""
    return (world_size, batch_size) == (2, 1) or (bool(panels) and (world_size, batch_size) == (1, 2))


def proposal_size_balance(fit, active_classes):
    """G1-6-11 weights from ordinary released boxes before augmentation."""
    dims = {im['id']: (im['width'], im['height']) for im in fit['images']}
    counts = [0, 0, 0]
    for ann in fit['annotations']:
        if ann.get('iscrowd') or ann.get('ignore') or ann.get('difficult'):
            continue
        if ann['category_id'] not in active_classes:
            raise ValueError('Unexpected unreleased category in proposal fit')
        width, height = dims[ann['image_id']]
        x, y, w, h = ann['bbox']
        if max(x, 0) >= min(x + w, width) or max(y, 0) >= min(y + h, height):
            continue
        counts[int(w * h >= 32**2) + int(w * h >= 96**2)] += 1
    if min(counts) <= 0:
        raise ValueError('Missing released proposal size group')
    scale = sum(counts) / sum(math.sqrt(n) for n in counts)
    return dict(counts=counts, weights=[scale / math.sqrt(n) for n in counts])


def fit_finetune_lr_source(args, plan):
    source = plan.get('finetune_lr_branch')
    if source is None:
        return None
    path = Path(source['plan'])
    if args.owod_phase != 'finetune' or file_sha256(path) != source['plan_sha256']:
        raise ValueError('Fit-only learning-rate branch requires the original finetune plan')
    original = read_json(path)
    # Only the balanced-finetune learning rate can differ from the archived arm.
    baseline = dict(plan)
    del baseline['finetune_lr_branch']
    baseline['optimization'] = dict(baseline['optimization'])
    finetune = baseline['optimization']['balanced_finetune']
    original_lr = original['optimization']['balanced_finetune']['lr']
    baseline['optimization']['balanced_finetune'] = dict(finetune, lr=original_lr)
    if (baseline != original or not math.isfinite(finetune['lr']) or finetune['lr'] <= 0
            or finetune['lr'] == original_lr
            or not args.pretrained or file_sha256(Path(args.pretrained)) != source['checkpoint_sha256']):
        raise ValueError('Fit-only learning-rate branch changed its shared data or increment checkpoint')
    return source['plan_sha256'], original['optimization']['increment']['rounds'] - 1


def fit_finetune_distill_source(args, plan):
    source = plan.get('finetune_distill_branch')
    if source is None:
        return None
    path = Path(source['plan'])
    if ('finetune_lr_branch' in plan or args.owod_phase != 'finetune'
            or file_sha256(path) != source['plan_sha256']):
        raise ValueError('Fit-only distillation branch requires the original finetune plan')
    original = read_json(path)
    baseline = {key: value for key, value in plan.items() if key != 'finetune_distill_branch'}
    coefficient = plan['adaptation']['distill_class_coef']
    original_coefficient = original['adaptation']['distill_class_coef']
    baseline['adaptation'] = dict(plan['adaptation'], distill_class_coef=original_coefficient)
    if (baseline != original or not math.isfinite(coefficient) or coefficient <= 0
            or coefficient == original_coefficient or not args.pretrained
            or file_sha256(Path(args.pretrained)) != source['checkpoint_sha256']):
        raise ValueError('Fit-only distillation branch changed more than the coefficient or changed its parent')
    return source['plan_sha256'], original['optimization']['increment']['rounds'] - 1


def fit_masked_finetune_source(args, plan):
    source = plan.get('masked_finetune_branch')
    if source is None:
        return None
    path = Path(source['plan'])
    if (args.owod_phase != 'finetune' or 'finetune_lr_branch' in plan or 'finetune_distill_branch' in plan
            or file_sha256(path) != source['plan_sha256']):
        raise ValueError('Masked finetune branch requires its original increment plan')
    original = read_json(path)
    baseline = {key: value for key, value in plan.items() if key != 'masked_finetune_branch'}
    baseline['optimization'] = dict(baseline['optimization'])
    duration = baseline['optimization']['balanced_finetune']
    original_duration = original['optimization']['balanced_finetune']
    original_lr = original_duration['lr']
    rank = source['known_rank_coef']
    protections = source.get('protections')
    current_positive_weight = source.get('current_positive_weight', 1.)
    valid_rank = rank in (0., 1.)
    if original['adaptation'].get('current_distill_finetune') is True:
        valid_rank = (original['protocol'] == 'm-owodb' and 'parent_screen' in original
                      and protections is None and 0. <= rank < 1.)
        valid_schedule = duration == original_duration
    elif protections is None:
        baseline['optimization']['balanced_finetune'] = dict(duration, lr=original_lr)
        valid_schedule = (duration['lr'] in (original_lr, original_lr / 2)
                          and (rank or duration['lr'] != original_lr))
    else:
        if (not isinstance(protections, list) or not 1 <= len(protections) <= 2
                or any(item not in ('current_distill', 'short_2ep', 'protected_decoder') for item in protections)
                or len(set(protections)) != len(protections)):
            raise ValueError('Unregistered masked finetune protections')
        expected_duration = dict(original_duration)
        if 'short_2ep' in protections:
            expected_duration.update(rounds=2, lr_drop=1)
        valid_schedule = (rank == 1. and original_duration['rounds'] == 4
                          and original_duration['lr_drop'] == 3 and original_lr == 1.5e-5
                          and original['adaptation']['finetune_distill_class_coef'] == 2.
                          and duration == expected_duration
                          and args.decoder_bbox_lr_mult == (0.1 if 'protected_decoder' in protections else 1.))
        baseline['optimization']['balanced_finetune'] = original_duration
    double_current = current_positive_weight == 2.
    if (current_positive_weight != 1. and not (double_current and rank == 0.
            and original['protocol'] == 'm-owodb' and 'parent_screen' in original
            and original['adaptation'].get('current_distill_finetune') is True and protections is None)):
        raise ValueError('Expected the registered rank-zero Current-positive finetune arm')
    if (baseline != original or not original.get('training_class_mask')
            or original['adaptation']['localization'] != 'decoder-bbox'
            or original['adaptation']['duplicate_novelty_iou'] is not None
            or not valid_rank or args.discovery_known_rank_coef != rank
            or not valid_schedule
            or not args.pretrained or file_sha256(Path(args.pretrained)) != source['checkpoint_sha256']):
        raise ValueError('Masked finetune branch changed its parent or a setting outside the registered comparison')
    if protections is not None:
        args.owod_fit_masked_finetune_protections = protections
    args.owod_fit_double_current_positives = double_current
    return source['plan_sha256'], original['optimization']['increment']['rounds'] - 1


def configure_run(args):
    if getattr(args, 'disable_finetune_pseudo_unknown', False) and not args.owod_discovery:
        raise ValueError('--disable-finetune-pseudo-unknown requires discovery')
    panels = getattr(args, 'training_panels', None)
    drop8 = getattr(args, 'panel_task2_drop8', False)
    if drop8 and not (panels and args.full_10plus3 and args.owod_discovery
                      and args.owod_stage == 1 and args.owod_phase in ('increment', 'finetune')
                      and args.batch_size == 2 and getattr(args, 'world_size', 1) == 1):
        raise ValueError('Task 2 LR comparison requires the 1x2 M discovery panel run')
    old_pseudo_filter = getattr(args, 'discovery_filter_teacher_old_pseudo', False)
    if old_pseudo_filter and not (panels and args.full_10plus3 and args.owod_discovery
                                  and args.owod_stage == 1 and args.owod_phase in ('increment', 'finetune')
                                  and args.batch_size == 2 and getattr(args, 'world_size', 1) == 1):
        raise ValueError('Teacher old-box pseudo filter requires the 1x2 M discovery Task 2 panel run')
    l2_fast = getattr(args, 'l2_fast_subset', '')
    confirm = getattr(args, 'l2_confirm_seal', None)
    if confirm and not (panels and args.full_10plus3 and args.owod_discovery
                        and args.owod_stage == 1 and args.owod_phase in ('increment', 'finetune')
                        and args.batch_size == 2 and getattr(args, 'world_size', 1) == 1
                        and not (l2_fast or drop8 or old_pseudo_filter or args.start_epoch)
                        and (args.owod_phase == 'increment' or args.disable_finetune_pseudo_unknown)):
        raise ValueError('L2-Confirm requires the 1x2 Task 2 discovery panels, 10+3 and no finetune pseudo-unknowns')
    if l2_fast and not (panels and args.full_10plus3 and args.owod_discovery
                        and args.owod_stage == 1 and args.owod_phase in ('increment', 'finetune')
                        and args.batch_size == 2 and getattr(args, 'world_size', 1) == 1):
        raise ValueError('L2-Fast subset requires the 1x2 M discovery Task 2 panel run')
    increment_drop8 = drop8 and args.owod_phase == 'increment'
    if panels and (not args.full_10plus3 or args.owod_screening or args.screen_author_eval
                   or project_recipe(args) or getattr(args, 'owod_fit_diagnostic', None)):
        raise ValueError('Training-source panels require a dedicated 10+3 plan')
    if getattr(args, 'task2_refill_same_class_overlap', False) and not getattr(args, 'task2_protected_refill', False):
        raise ValueError('Same-class overlap requires Task 2 protected refill')
    if getattr(args, 'task2_protected_refill', False) and not (
            args.owod_manifest and args.owod_discovery and args.owod_stage == 1
            and args.owod_phase == 'finetune' and args.discovery_scoring == 'focal'
            and args.owod_recipe == 'ow-detr-paper'):
        raise ValueError('Protected refill requires OWOD Task 2 finetune with focal discovery and the OW-DETR recipe')
    tail = getattr(args, 'screen_tail_positive_ids', None)
    if tail and not (args.owod_screening and args.screen_branch_checkpoint and args.owod_discovery
                     and args.owod_stage == 1 and args.owod_phase == 'increment' and not args.teacher_completion):
        raise ValueError('Tail positive weighting requires released GT in shared-parent Task 2 increment screening')
    if (getattr(args, 'screen_double_old_box_loss', False) or getattr(args, 'screen_double_current_positives', False)) and not (
            args.owod_screening and args.screen_branch_checkpoint and args.owod_discovery
            and args.owod_stage == 1 and args.owod_phase == 'finetune' and not args.teacher_completion):
        raise ValueError('Matched GT weighting requires shared-parent Task 2 discovery screening finetuning on released GT')
    if getattr(args, 'screen_double_previous_hard_negatives', False) and not (
            args.owod_manifest and args.owod_screening and args.screen_branch_checkpoint and args.owod_discovery
            and args.owod_stage == 1 and args.owod_phase == 'finetune' and not args.teacher_completion
            and not args.two_stage):
        raise ValueError('Previous hard negatives require one-stage Task 2 discovery screening finetuning on released GT')
    if getattr(args, 'screen_double_current_low_iou_boxes', False) and not (
            args.owod_manifest and args.owod_screening and args.screen_branch_checkpoint and args.owod_discovery
            and args.owod_stage == 1 and args.owod_phase == 'finetune' and not args.teacher_completion
            and not args.two_stage and not args.screen_double_old_box_loss
            and not args.screen_double_previous_hard_negatives and not args.screen_double_current_positives):
        raise ValueError('Low-IoU current box weighting requires the paired one-stage Task 2 finetune')
    if getattr(args, 'screen_annotated_distill', False) and not (
            args.owod_screening and args.screen_branch_checkpoint and args.owod_discovery
            and args.owod_stage == 1 and args.owod_phase == 'finetune'
            and not args.screen_no_distill and not args.discovery_no_keep):
        raise ValueError('Annotated distillation requires shared-parent Task 2 discovery screening finetuning')
    exposure = getattr(args, 'screen_exposure', '')
    pool = getattr(args, 'screen_sgd_pool', None)
    if pool:
        if (not args.owod_screening or not args.screen_branch_checkpoint or not args.owod_discovery
                or not args.screen_author_eval or args.owod_stage != 1 or args.cache_mode or args.replay_sampling_fraction
                or exposure or args.teacher_completion or file_sha256(Path(pool[0])) != pool[1]):
            raise ValueError('Alternating SGD requires a verified pool in shared-parent Task 2 discovery screening')
    if exposure and not (exposure in ('repeat', 'alternate') and args.owod_stage == 1
                         and args.owod_screening and args.screen_branch_checkpoint and args.screen_author_eval
                         and not args.cache_mode and not args.replay_sampling_fraction):
        raise ValueError('Exposure sampling requires shared-parent Task 2 screening without cache or replay sampling')
    offset = getattr(args, 'discovery_pseudo_epoch_offset', 0)
    if offset < 0 or (offset and not (getattr(args, 'owod_discovery', False)
            and getattr(args, 'owod_screening', '') and args.owod_phase == 'finetune')):
        raise ValueError('A pseudo epoch offset requires screening discovery finetuning')
    instance_mode = getattr(args, 'instance_mode', 'legacy')
    if instance_mode != 'legacy' and not getattr(args, 'owod_discovery', False):
        raise ValueError('Instance transfer requires discovery')
    small_box_supervision = (getattr(args, 'screen_small_box_extent', False)
                             or getattr(args, 'screen_small_box_quality_rank', False))
    rank_scale = getattr(args, 'screen_rank_feature_grad_scale', 1.)
    detach_rank = getattr(args, 'screen_detach_rank_features', False)
    if getattr(args, 'screen_shortlist_localization', False) and not (
            getattr(args, 'screen_level_alignment', False) and not getattr(args, 'screen_within_class_rank', False)
            and args.owod_screening and args.owod_stage == 0 and args.owod_phase == 'increment'
            and getattr(args, 'screen_coverage_rank', False) and not args.screen_author_eval):
        raise ValueError('Shortlist localization requires the original M Task 1 level-alignment screen')
    if getattr(args, 'screen_within_class_rank', False) and not (
            getattr(args, 'screen_level_alignment', False) and getattr(args, 'screen_matched_rank', False)
            and getattr(args, 'screen_detach_matched_objectness', False) and args.owod_screening
            and args.owod_stage == 0 and args.owod_phase == 'increment' and not args.screen_author_eval):
        raise ValueError('Within-class ranking requires the matched Task 1 level-alignment screen')
    if (getattr(args, 'screen_level_alignment', False)
            and not getattr(args, 'screen_isolate_proposal_balance', False)):
        raise ValueError('Cross-level quality alignment requires the isolated proposal screening recipe')
    if (getattr(args, 'screen_isolate_proposal_balance', False)
            and getattr(args, 'screen_proposal_size_weights', None) is None):
        raise ValueError('Proposal gradient isolation requires the fixed size weights')
    if (getattr(args, 'screen_proposal_size_weights', None) is not None
            and not getattr(args, 'screen_detach_matched_objectness', False)):
        raise ValueError('Proposal size balance requires the isolated matched-class screen')
    if getattr(args, 'screen_detach_matched_objectness', False) and not getattr(args, 'screen_matched_rank', False):
        raise ValueError('Detaching matched objectness requires the matched ranking screen')
    if getattr(args, 'screen_matched_rank', False) and not getattr(args, 'screen_unknown_rank', False):
        raise ValueError('The joint rank screen requires the paired unknown margin')
    if getattr(args, 'screen_unknown_rank', False) and (
            not getattr(args, 'screen_coverage_rank', False) or args.discovery_scoring != 'focal'
            or args.owod_recipe != 'ow-detr-paper' or args.num_queries != 100 or args.discovery_warmup != 1):
        raise ValueError('Unknown rank requires the matched focal M Task 1 coverage screen')
    if not 0. <= rank_scale <= 1. or (detach_rank and rank_scale != 1.):
        raise ValueError('Use a rank feature gradient scale in [0, 1] or the legacy detach switch')
    if getattr(args, 'screen_coverage_rank', False):
        if (not detach_rank or small_box_supervision or getattr(args, 'g1_6_bank', False)
                or project_recipe(args) or not args.owod_screening or not args.owod_manifest
                or args.owod_stage != 0 or args.owod_phase != 'increment' or args.screen_author_eval
                or instance_mode != 'matched' or not args.owod_discovery):
            raise ValueError('Coverage ranking requires isolated Task 1 matched screening with detached features')
    elif (detach_rank or rank_scale != 1.) and not getattr(args, 'screen_small_box_quality_rank', False):
        raise ValueError('Rank feature gradient scaling requires the auxiliary small-box ranking loss')
    if small_box_supervision and not (
            instance_mode != 'legacy' and args.owod_screening and args.owod_manifest
            and args.owod_stage == 0 and args.owod_phase == 'increment' and not args.screen_author_eval):
        raise ValueError('Small-box supervision requires released-only Task 1 discovery screening')
    if getattr(args, 'screen_author_eval', False) and not getattr(args, 'owod_screening', ''):
        raise ValueError('screen-author-eval requires a verified diagnostic training subset')
    localization = getattr(args, 'graph_localization', 'frozen')
    encoder_only = localization == 'decoder-bbox-increment-encoder-only'
    if encoder_only and not l2_fast:
        raise ValueError('Encoder-only adaptation requires the L2-Fast Task 2 subset')
    decoder_bbox_lr_mult = getattr(args, 'decoder_bbox_lr_mult', 1.)
    opens_decoder = encoder_only or localization in (
        'decoder-bbox', 'decoder-bbox-increment-quality', 'decoder-bbox-increment-encoder-ffn')
    if localization == 'decoder-bbox-increment-quality' and instance_mode == 'legacy':
        raise ValueError('Proposal quality training requires the instance proposal model')
    if (not 0 < decoder_bbox_lr_mult <= 1
            or (decoder_bbox_lr_mult != 1. and not opens_decoder)):
        raise ValueError('Decoder/bbox LR multiplier must be in (0, 1] and requires decoder-bbox when reduced')
    screening_branch = getattr(args, 'screen_branch_checkpoint', '') and getattr(args, 'screen_author_eval', False)
    fit_branch = getattr(args, 'owod_fit_diagnostic', None) and opens_decoder
    schedule = project_schedule(args)
    # The legacy plan and both G1-6-11 schedules share Task 1.
    full_10plus3 = getattr(args, 'full_10plus3', False)
    gated_recipe = project_recipe(args)
    use_g1_6_11 = gated_recipe == 'g1_6_11' or full_10plus3
    locked_discovery = bool(gated_recipe) or (full_10plus3 and args.owod_discovery)
    if schedule:
        epochs = schedule.for_phase(args.owod_phase)
        rates = G1_5_FINETUNE_LR if args.owod_phase == 'finetune' else G1_5_INCREMENT_LR
        # Both L2-Fast arms keep their localization policy across the checkpoint
        # transition, but only the increment changes the backbone learning rate.
        if l2_fast and args.owod_stage == 1 and args.owod_phase == 'increment':
            if encoder_only:
                rates = (G1_5_INCREMENT_LR[0], 0.)
            elif localization == 'decoder-bbox-increment-encoder' and args.lr_backbone == 1e-6:
                if args.lr_backbone_names != ['backbone.0']:
                    raise ValueError('L2-Fast low LR applies only to backbone.0')
                rates = (G1_5_INCREMENT_LR[0], 1e-6)
        if gated_recipe:
            # Retain the existing g1_5_schedule checkpoint field for older runs.
            setattr(args, f'{gated_recipe}_schedule', schedule.label)
            args.formal = args.paper_schedule = schedule == FORMAL
    if use_g1_6_11:
        g1_6_11_tuple = (args.epochs, args.epochs, args.epochs) if l2_fast else (epochs, 8 if increment_drop8 else epochs, epochs)
        if (not args.owod_manifest or args.owod_stage not in range(4)
                or args.owod_recipe != 'ow-detr-paper' or not args.backbone_weights
                or args.owod_screening or getattr(args, 'owod_fit_diagnostic', None) or args.skip_eval
                or args.seed != 42 or args.batch_size not in ((1, 2) if panels else (1,))
                or args.sgd or args.pause_after_epochs
                or (args.epochs, args.lr_drop, args.eval_interval) != g1_6_11_tuple
                or (args.lr, args.lr_backbone) != rates or args.num_queries != 100
                or args.paper_baseline or args.with_tree or args.discovery_warmup != 1
                or (not args.owod_discovery and (args.graph_routed_adapter or args.old_class_distillation))):
            raise ValueError('Unexpected G1-6-11 or control training configuration')
    if getattr(args, 'g1_6_bank', False):
        if (locked_discovery or not args.owod_manifest or not args.owod_discovery or args.owod_stage != 0
                or args.owod_phase != 'increment' or not args.owod_screening or getattr(args, 'masks', False)):
            raise ValueError('The G1-6 bank is a Task 1 increment diagnostic on a sealed screening subset, not a G1-5 formal chain')
        if getattr(args, 'world_size', 1) != 1:
            raise ValueError('The G1-6 bank keeps a rank-local store and supports one process only')
    if locked_discovery:
        stage = args.owod_stage
        allowed_loc = ('decoder-bbox',) if stage else ('frozen',)
        if l2_fast and stage == 1:
            allowed_loc += ('decoder-bbox-increment-encoder', 'decoder-bbox-increment-encoder-only')
        elif confirm:
            allowed_loc += ('decoder-bbox-increment-encoder',)
        expected_tuple = (args.epochs, args.epochs, args.epochs) if l2_fast else (epochs, 8 if increment_drop8 else epochs, epochs)
        if (not args.owod_manifest or stage not in range(4) or args.owod_recipe != 'ow-detr-paper'
                or not args.owod_discovery or not args.graph_routed_adapter or instance_mode != 'matched'
                or args.discovery_scoring != 'focal' or localization not in allowed_loc
                or args.owod_screening or getattr(args, 'owod_fit_diagnostic', None) or args.skip_eval
                or args.discovery_no_keep or args.task2_protected_refill or args.discovery_known_rank_coef != 0.
                or args.distill_class_coef != 2. or args.distill_bbox_coef != 5. or decoder_bbox_lr_mult != 1.
                or (args.epochs, args.lr_drop, args.eval_interval) != expected_tuple
                or (args.lr, args.lr_backbone) != rates):
            raise ValueError('Expected the locked full-data discovery schedule')
        args.discovery_duplicate_novelty_iou = .5 if stage == 0 and gated_recipe == 'g1_5' else None
        args.discovery_ambiguous_objectness_weight = 1.
    if opens_decoder and not (
            locked_discovery or
            ((screening_branch or fit_branch)
             and getattr(args, 'graph_routed_adapter', False) and args.owod_stage == 1)):
        raise ValueError('decoder-bbox requires the G1-5 chain or a shared-parent Task 2 diagnostic')
    risk_mode = getattr(args, 'graph_risk_mode', 'learned')
    compute = getattr(args, 'graph_adapter_compute', 'loop')
    if risk_mode not in ('learned', 'disabled') or compute not in ('loop', 'batched'):
        raise ValueError('Invalid graph risk or adapter compute mode')
    if risk_mode != 'learned' or compute != 'loop':
        if not (getattr(args, 'owod_discovery', False) or getattr(args, 'graph_routed_adapter', False)):
            raise ValueError('Graph runtime/ablation options require graph-routed adapters')
    if risk_mode == 'disabled':
        if getattr(args, 'screen_branch_checkpoint', ''):
            raise ValueError('Disabled risk requires an independent task chain, not a shared GNN parent')
        if getattr(args, 'graph_gnn_checkpoint', ''):
            raise ValueError('Disabled risk cannot consume a graph GNN checkpoint')
        args.graph_risk_beta = 0.
    ramp_epochs = getattr(args, 'discovery_pseudo_ramp_epochs', 0)
    objectness_loss = getattr(args, 'discovery_objectness_loss', 'balanced-bce')
    pseudo_normalization = getattr(args, 'discovery_pseudo_normalization', 'weight-sum')
    known_rank_coef = getattr(args, 'discovery_known_rank_coef', 0.)
    duplicate_rank_coef = getattr(args, 'discovery_duplicate_rank_coef', 0.)
    feature_grad_scale = getattr(args, 'discovery_feature_grad_scale', 1.)
    background_negative = getattr(args, 'discovery_background_negative', False)
    if background_negative and not getattr(args, 'owod_discovery', False):
        raise ValueError('Discovery background negatives require discovery')
    if (not math.isfinite(known_rank_coef) or known_rank_coef < 0
            or not math.isfinite(feature_grad_scale) or not 0 <= feature_grad_scale <= 1):
        raise ValueError('Invalid discovery stability configuration: rank coefficient >= 0, gradient scale in [0, 1]')
    if not math.isfinite(duplicate_rank_coef) or duplicate_rank_coef < 0:
        raise ValueError('discovery_duplicate_rank_coef must be finite and nonnegative')
    if duplicate_rank_coef and not (
            getattr(args, 'owod_discovery', False) and getattr(args, 'owod_screening', '')
            and args.owod_stage == 0 and args.owod_phase == 'increment'
            and getattr(args, 'discovery_scoring', 'hierarchical') == 'focal'):
        raise ValueError('Duplicate novelty ranking requires focal discovery in Task 1 screening')
    stability_experiment = known_rank_coef > 0 or feature_grad_scale != 1.
    if objectness_loss not in ('balanced-bce', 'focal') or pseudo_normalization not in ('weight-sum', 'count'):
        raise ValueError('Invalid discovery loss configuration')
    loss_experiment = objectness_loss != 'balanced-bce' or pseudo_normalization != 'weight-sum'
    if (loss_experiment or stability_experiment) and not getattr(args, 'owod_discovery', False):
        raise ValueError('Discovery loss options require discovery')
    if ramp_epochs < 0 or (ramp_epochs and not getattr(args, 'owod_discovery', False)):
        raise ValueError('discovery_pseudo_ramp_epochs must be nonnegative and requires discovery')
    if getattr(args, 'pause_after_epochs', 0):
        from util.training_runtime import training_epoch_limit
        training_epoch_limit(args)
    if getattr(args, 'screen_no_distill', False) and not (
            getattr(args, 'owod_screening', '') and getattr(args, 'screen_branch_checkpoint', '')
            and args.owod_stage == 1 and getattr(args, 'owod_discovery', False)):
        raise ValueError('screen-no-distill requires shared-parent discovery screening Task 2')
    if getattr(args, 'owod_discovery', False):
        if getattr(args, 'discovery_saliency_match_count', False) and args.discovery_saliency_top_points is None:
            raise ValueError('Matching the original count requires alternate saliency gates')
        from models.graph_local.discovery import (DISCOVERY_VERSION, DISCOVERY_RAMP_VERSION,
                                                  DISCOVERY_LOSS_VERSION, DISCOVERY_STABILITY_VERSION,
                                                  DISCOVERY_BACKGROUND_VERSION)
        args.discovery_pseudo_ramp_epochs = ramp_epochs
        args.discovery_objectness_loss = objectness_loss
        args.discovery_pseudo_normalization = pseudo_normalization
        args.discovery_known_rank_coef = known_rank_coef
        args.discovery_feature_grad_scale = feature_grad_scale
        args.discovery_background_negative = background_negative
        args.discovery_version = (DISCOVERY_BACKGROUND_VERSION if background_negative else
                                  DISCOVERY_STABILITY_VERSION if stability_experiment else
                                  DISCOVERY_LOSS_VERSION if loss_experiment else
                                  DISCOVERY_RAMP_VERSION if ramp_epochs else DISCOVERY_VERSION)
        if instance_mode != 'legacy':
            from models.graph_local.instance_transfer import bank_settings
            args.discovery_version = 10
            args.instance_settings = bank_settings(getattr(args, "expanded_instance_bank", False))
        args.graph_routed_adapter = True
    if getattr(args, 'initialization_audit', '') and not (
            getattr(args, 'owod_discovery', False) and args.owod_stage == 0
            and args.owod_phase == 'increment'
            and not args.pretrained and not getattr(args, 'owod_screening', '')):
        raise ValueError('Initialization audit requires a fresh full-data discovery Task 1')
    requested = bool(args.owod_manifest or args.owod_known_class_ids is not None or args.paper_baseline
                     or getattr(args, 'owod_fit_diagnostic', None)
                     or getattr(args, 'graph_routed_adapter', False))
    if not requested:
        return
    if not args.owod_manifest or args.owod_stage is None:
        raise ValueError('OWOD experiments require an author-release manifest and stage')
    if panels:
        from tools.owod.screening_data import experiment_files
        from tools.owod.training_panels import DINO
        manifest, files = experiment_files(args, args.owod_stage)
        if confirm:
            args.l2_confirm_seal_sha256 = confirm[1]
            args.l2_confirm_subset_sha256 = manifest['l2_confirm_subset_sha256']
        if manifest['protocol'] == 'm-owodb' and args.owod_discovery and args.owod_stage == 0:
            raise ValueError('M discovery must reuse the archived Task 1 checkpoint')
        args.owod_screening_sha256 = panels[1]
        if drop8 and manifest['protocol'] != 'm-owodb':
            raise ValueError('Task 2 LR comparison is limited to M-OWODB')
        args.formal = args.paper_comparable = False
        args.author_test_evaluations = 0
    else:
        manifest, files = stage_files(Path(args.owod_manifest), args.owod_stage)
    recipe = getattr(args, 'owod_recipe', None)
    if recipe not in ('ore-paper', 'ow-detr-paper'):
        raise ValueError('OWOD runs must explicitly select --owod-recipe ore-paper or ow-detr-paper')
    if recipe == 'ore-paper' and manifest['protocol'] != 'm-owodb':
        raise ValueError('ORE 2021 does not define an S-OWODB recipe')
    phase = args.owod_phase
    if phase == 'finetune' and args.owod_stage == 0:
        raise ValueError('Task 1 has no incremental balanced-finetuning phase')
    expected_train = files['increment_train' if phase == 'increment' else 'train']
    expected_val = files['known' if panels else 'full_val']
    if l2_fast:
        spec_path = Path(l2_fast).resolve()
        spec = read_json(spec_path)
        if spec.get('kind') == 'l2_confirm_task2':
            raise ValueError('L2-Confirm requires --l2-confirm-seal')
        if spec.get('parent_panel_sha256') != panels[1] or spec.get('paper_comparable') is not False:
            raise ValueError('L2-Fast subset must match the sealed training-panels SHA-256')
        for key in ('increment_train', 'known'):
            target = Path(spec['files'][key])
            if file_sha256(target) != spec['sha256'][key]:
                raise ValueError(f'L2-Fast subset file changed: {target}')
        if phase == 'increment':
            expected_train = Path(spec['files']['increment_train'])
        expected_val = Path(spec['files']['known'])
        # VOC tie ordering must follow the sealed subset, not its larger parent panel.
        order = [image['owod_source_id'] for image in read_json(expected_val)['images']]
        if len(set(order)) != len(order) or not set(order).issubset(manifest['evaluation']['image_source_ids']):
            raise ValueError('L2-Fast validation IDs must be unique members of the sealed known panel')
        manifest['evaluation']['image_source_ids'] = order
        args.l2_fast_subset_sha256 = file_sha256(spec_path)
    for field, expected in [('train_ann', expected_train), ('val_ann', expected_val)]:
        supplied = getattr(args, field, '')
        if confirm and supplied and Path(supplied).resolve() != expected.resolve():
            raise ValueError(f'L2-Confirm cannot override the sealed {field}')
        if supplied and file_sha256(Path(supplied)) != file_sha256(expected):
            raise ValueError(f'{field} does not match the official {phase} phase; {RETIRED_MESSAGE}')
        setattr(args, field, str(expected))
    record = manifest['stages'][args.owod_stage]
    previous = [c for c in manifest['category_order_source_ids'] if
                c in set(record['active_classes']) - set(record['classes'])]
    for field, values in [('owod_known_class_ids', record['active_classes']),
                          ('owod_current_class_ids', record['classes']),
                          ('owod_previous_class_ids', previous)]:
        supplied = getattr(args, field)
        if supplied is not None and set(supplied) != set(values):
            raise ValueError(f'{field} differs from the author-defined stage')
        setattr(args, field, values)
    if tail and (not set(tail).issubset(record['classes']) or len(set(tail)) != len(tail)):
        raise ValueError('Tail positive weights require distinct current class IDs')
    args.owod_image_root = str(resolve_image_root(Path(args.owod_manifest), manifest))
    if not Path(args.owod_image_root).is_dir():
        raise FileNotFoundError(f'Benchmark images missing: {args.owod_image_root}')
    if args.lightweight or args.no_augmentation or args.replay_sampling_fraction:
        raise ValueError('Old lightweight/overfit/custom replay-exposure settings are retired for OWOD')
    if args.owod_stage > 0 and not (args.pretrained or args.resume):
        raise ValueError('Incremental tasks must continue the preceding task checkpoint')
    if args.owod_stage == 0 and args.pretrained:
        raise ValueError('Task 1 cannot load a COCO detector checkpoint; use backbone-only pretraining')
    if manifest['protocol'] == 's-owodb' and not args.backbone_weights:
        raise ValueError('S-OWODB original OW-DETR setting requires --backbone-weights with DINO ResNet-50 weights')
    args.owod_manifest_sha256 = file_sha256(Path(args.owod_manifest))
    args.backbone_weights_sha256 = file_sha256(Path(args.backbone_weights)) if args.backbone_weights else None
    if panels and args.backbone_weights_sha256 != DINO:
        raise ValueError('Panel chains require the pinned DINO R50 backbone')
    args.owod_evaluation = manifest['evaluation']
    args.owod_protocol = manifest['protocol']
    if use_g1_6_11:
        args.full_task1_balance = (proposal_size_balance(read_json(expected_train), record['classes'])
                                   if args.owod_discovery and args.owod_stage == 0 else None)
    if getattr(args, 'screen_coverage_rank', False) and args.owod_protocol != 'm-owodb':
        raise ValueError('Coverage ranking is registered for M-OWODB only')
    args.owod_max_detections = 50 if (manifest['protocol'] == 's-owodb'
                                   or getattr(args, 'owod_recipe', None) == 'ow-detr-paper') else 100
    args.paper_comparable_protocol = not panels
    fit = getattr(args, 'owod_fit_diagnostic', None)
    if fit:
        screened_fit = bool(args.owod_screening)
        if (args.owod_stage != 1 or (manifest['protocol'] == 's-owodb' and not screened_fit)
                or args.eval or not args.skip_eval
                or getattr(args, 'screen_author_eval', False)
                or not args.owod_discovery or args.instance_mode != 'matched'
                or args.discovery_scoring != 'focal'):
            raise ValueError('Fit-only control requires native Task 2 training without inline scoring')
        from tools.owod.screening_data import task2_fit_files
        plan, fit_files = task2_fit_files(manifest, files, *fit)
        if plan['data_manifest']['sha256'] != args.owod_manifest_sha256:
            raise ValueError('Fit-only control manifest differs from the plan')
        if screened_fit != ('parent_screen' in plan):
            raise ValueError('Task 2 fit must retain its registered parent screen provenance')
        if screened_fit:
            screen = Path(args.owod_screening).resolve()
            registered_screen = plan['parent_screen']
            if screen != Path(registered_screen['path']).resolve() or file_sha256(screen) != registered_screen['sha256']:
                raise ValueError('Task 2 fit requires the preceding matched parent screening plan')
            args.owod_screening_sha256 = registered_screen['sha256']
            args.owod_fit_screened_parent = True
            current_distill = plan['adaptation']['current_distill_finetune']
            if not isinstance(current_distill, bool) or current_distill != (plan['adaptation']['localization'] == 'decoder-bbox'):
                raise ValueError('Invalid registered Task 2 finetune protection')
            current_distill = current_distill and phase == 'finetune'
            expected_rank = float(current_distill)
            if current_distill and 'masked_finetune_branch' in plan:
                expected_rank = plan['masked_finetune_branch']['known_rank_coef']
            if known_rank_coef != expected_rank:
                raise ValueError('Task 2 ranking loss must follow the registered finetune protection')
            if current_distill:
                args.owod_fit_masked_finetune_protections = ['current_distill']
        optimization = plan['optimization']
        duration = optimization['increment' if phase == 'increment' else 'balanced_finetune']
        expected = (optimization['seed'], optimization['batch_per_gpu'], duration['rounds'],
                    duration.get('lr_drop', duration['rounds']), duration['lr'],
                    duration['backbone_lr'], optimization['weight_decay'])
        if (args.seed, args.batch_size, args.epochs, args.lr_drop, args.lr, args.lr_backbone, args.weight_decay) != expected:
            raise ValueError('Fit-only control optimizer schedule differs from the plan')
        if phase == 'increment' and (file_sha256(Path(args.pretrained)) != plan['parent']['fresh_formal_parent']['sha256']
                or file_sha256(Path(args.graph_gnn_checkpoint)) != plan['parent']['parent_gnn']['sha256']):
            raise ValueError('Fit-only control requires the registered Task 1 checkpoint and GNN')
        adaptation = plan.get('adaptation')
        mask = plan.get('training_class_mask')
        increment_giou_weight = plan.get('increment_current_low_iou_giou_weight')
        if increment_giou_weight is not None and not (
                increment_giou_weight == 2. and manifest['protocol'] == 'm-owodb' and screened_fit
                and mask and localization == 'decoder-bbox' and not args.two_stage and not args.teacher_completion
                and not getattr(args, 'screen_double_old_box_loss', False)
                and not getattr(args, 'screen_double_current_low_iou_boxes', False)):
            raise ValueError('Matched Current GIoU weighting requires the registered M Task 2 fit')
        args.owod_fit_double_increment_current_giou = increment_giou_weight == 2. and phase == 'increment'
        coefficient = adaptation['distill_class_coef'] if adaptation else None
        if mask is not None:
            args.owod_current_class_ids = mask['visible_current']
            args.owod_known_class_ids = previous + mask['visible_current']
            args.discovery_duplicate_novelty_iou = adaptation['duplicate_novelty_iou']
            if args.discovery_duplicate_novelty_iou not in (None, .5):
                raise ValueError('Invalid registered duplicate novelty IoU')
            if phase == 'finetune':
                coefficient = adaptation['finetune_distill_class_coef']
        if adaptation is None:
            if opens_decoder:
                raise ValueError('Fit-only decoder/bbox adaptation requires a registered arm')
        elif (not args.graph_routed_adapter or not args.old_class_distillation
              or (adaptation['localization'] != 'frozen' and not opens_decoder)
              or localization != adaptation['localization']
              or not math.isfinite(coefficient) or coefficient <= 0
              or args.distill_class_coef != coefficient):
            raise ValueError('Fit-only decoder and old-class distillation settings differ from the registered arm')
        args.owod_fit_adaptation = adaptation
        args.owod_fit_training_class_mask = mask
        args.owod_fit_diagnostic_sha256 = fit[1]
        args.owod_fit_finetune_lr_source = fit_finetune_lr_source(args, plan)
        args.owod_fit_finetune_distill_source = fit_finetune_distill_source(args, plan)
        args.owod_fit_masked_finetune_source = fit_masked_finetune_source(args, plan)
        args.train_ann = str(fit_files['increment_train' if phase == 'increment' else 'train'])
        # main constructs a validation loader even when evaluation is disabled.
        args.val_ann = args.train_ann
        args.paper_comparable_protocol = False
        args.owod_evaluation = {**manifest['evaluation'], 'known_only_screening': True, 'image_source_ids': []}
    if not getattr(args, 'graph_routed_adapter', False) and not getattr(args, 'paper_baseline', ''):
        args.control_postprocess_version = 'known-sigmoid-topk-v2'
    if getattr(args, 'screen_branch_checkpoint', ''):
        if not getattr(args, 'owod_screening', '') or args.owod_stage != 1:
            raise ValueError('Shared-parent branching is restricted to screening Task 2')
        args.screen_branch_checkpoint_sha256 = file_sha256(Path(args.screen_branch_checkpoint))
        args.screen_branch_gnn_sha256 = file_sha256(Path(args.graph_gnn_checkpoint))
        if args.owod_phase == 'increment' and (
                not args.pretrained or file_sha256(Path(args.pretrained)) != args.screen_branch_checkpoint_sha256):
            raise ValueError('Task 2 must initialize from the pinned common parent')
    if getattr(args, 'owod_screening', '') and not fit:
        from tools.owod.screening_data import screening_files
        _, screen_files = screening_files(Path(args.owod_manifest), Path(args.owod_screening), args.owod_stage)
        screen = read_json(Path(args.owod_screening))
        if exposure and not screen.get('exposure_first_source_ids'):
            raise ValueError('Exposure sampling requires a registered first image pool')
        # The original screen uses one seed for sampling and training. Replications
        # can register a training seed while keeping the same selected images.
        if args.seed != screen.get('training_seed', screen['seed']) or not getattr(args, 'owod_discovery', False):
            raise ValueError('Screen requires discovery method and the registered paired seed')
        args.owod_screening_sha256 = file_sha256(Path(args.owod_screening))
        args.train_ann = str(screen_files['increment_train' if phase == 'increment' else 'train'])
        args.val_ann = str(screen_files['full_val'])
        args.paper_comparable_protocol = False
        args.owod_evaluation = {**manifest['evaluation'], 'known_only_screening': True,
                               'image_source_ids': screen['heldout_source_ids']}
        if getattr(args, 'screen_author_eval', False):
            args.val_ann = str(files['full_val'])
            args.owod_evaluation = manifest['evaluation']
    if getattr(args, 'owod_discovery', False):
        discovery_teacher_completion = (
            args.teacher_completion and args.owod_stage == 1 and args.owod_phase == 'increment'
            and (bool(getattr(args, 'owod_screening', '')) or bool(panels))
            and not getattr(args, 'discovery_filter_teacher_old_pseudo', False)
            and set(args.teacher_old_class_ids or ()) == set(previous)
        )
        if (args.discovery_capacity < 1 or args.discovery_top_k < 1 or args.discovery_warmup < 0
                or not math.isfinite(args.discovery_min_support) or args.discovery_min_support <= 0
                or any(not math.isfinite(value) or not 0 < value <= 1 for value in
                       (args.discovery_transfer_threshold, args.discovery_saliency_threshold,
                        args.discovery_consistency_threshold))
                or (args.teacher_completion and not discovery_teacher_completion)):
            raise ValueError('Invalid discovery configuration or unsupported external teacher combination')
        if args.owod_stage > 0 and not args.discovery_no_keep:
            if not args.pretrained:
                raise ValueError('Discovery preservation requires its preceding --pretrained checkpoint, also on resume')
            args.old_class_distillation = True
            args.distill_old_class_ids = list(previous)
            if ((locked_discovery and phase == 'finetune')
                    or 'current_distill' in getattr(args, 'owod_fit_masked_finetune_protections', ())):
                args.distill_old_class_ids = list(args.owod_current_class_ids)
        if getattr(args, 'screen_no_distill', False):
            args.old_class_distillation = False
            args.distill_old_class_ids = []
    if getattr(args, 'graph_routed_adapter', False):
        if (args.with_tree or args.paper_baseline or args.neighbor_scoped_lora
                or args.reset_classifier or args.frozen_weights or args.masks
                or args.two_stage or args.off_projection_coef):
            raise ValueError('Graph-routed adapters require the plain one-stage detector without legacy LoRA')
        if (args.graph_adapter_rank < 1 or not 1 <= args.graph_adapter_last_n <= args.dec_layers
                or args.graph_sketch_max_images < 1
                or not math.isfinite(args.graph_risk_beta) or args.graph_risk_beta < 0
                or not math.isfinite(args.graph_route_loss_coef) or args.graph_route_loss_coef <= 0):
            raise ValueError('Invalid graph adapter method hyperparameters')
        if risk_mode == 'learned' and args.owod_stage > 0 and not args.resume and args.owod_phase == 'increment':
            if not Path(args.graph_gnn_checkpoint).is_file():
                raise ValueError('New task requires a calibrated preceding-stage --graph-gnn-checkpoint')


def validate_checkpoint(args, checkpoint, resume=False):
    if not getattr(args, 'owod_manifest', ''):
        return
    saved = checkpoint.get('args')
    panels = getattr(args, 'training_panels', None)
    # Enter the subset once from the verified Task 1 parent, including S's panel chain.
    for field in ('l2_confirm_seal_sha256', 'l2_confirm_subset_sha256'):
        expected = getattr(args, field, None)
        if expected is not None and not resume and args.owod_stage == 1 and args.owod_phase == 'increment':
            expected = None
        if getattr(saved, field, None) != expected:
            raise ValueError(f'Cannot mix L2-Confirm checkpoints or change {field}')
    archived_parent = bool(panels and not resume and args.owod_discovery and args.owod_protocol == 'm-owodb'
                           and args.owod_stage == 1 and args.owod_phase == 'increment')
    if archived_parent:
        from tools.owod.training_panels import verify_parent
        verify_parent(args.pretrained, checkpoint)
    elif getattr(saved, 'training_panels', None) != panels:
        raise ValueError('Cannot change the sealed panel plan within the chain')
    fit = getattr(args, 'owod_fit_diagnostic_sha256', None)
    saved_fit = getattr(saved, 'owod_fit_diagnostic_sha256', None)
    from_registered_parent = (fit and not saved_fit and not resume and args.owod_stage == 1
                              and args.owod_phase == 'increment' and getattr(saved, 'owod_stage', None) == 0)
    distill_source = getattr(args, 'owod_fit_finetune_distill_source', None)
    masked_finetune_source = getattr(args, 'owod_fit_masked_finetune_source', None)
    branch_source = masked_finetune_source or distill_source or getattr(args, 'owod_fit_finetune_lr_source', None)
    from_fit_increment = (fit and branch_source and not resume and args.owod_stage == 1
                          and args.owod_phase == 'finetune' and getattr(saved, 'owod_stage', None) == 1
                          and getattr(saved, 'owod_phase', None) == 'increment'
                          and (saved_fit, checkpoint.get('epoch')) == branch_source)
    if fit != saved_fit and not (from_registered_parent or from_fit_increment):
        raise ValueError('Cannot mix fit-only diagnostic and official checkpoints or change diagnostic plans')
    registered_adaptation = from_registered_parent and getattr(args, 'owod_fit_adaptation', None)
    from_masked_finetune_parent = from_fit_increment and masked_finetune_source
    mask = getattr(args, 'owod_fit_training_class_mask', None)
    if mask is not None and not from_registered_parent:
        if ((saved_fit != fit and not from_masked_finetune_parent)
                or getattr(saved, 'owod_fit_training_class_mask', None) != mask
                or getattr(saved, 'discovery_duplicate_novelty_iou', None) != args.discovery_duplicate_novelty_iou
                or getattr(saved, 'owod_current_class_ids', None) != mask['visible_current']
                or getattr(saved, 'owod_known_class_ids', None) != args.owod_known_class_ids):
            raise ValueError('Masked Task 2 requires the same registered classes and duplicate setting')
    masked_phase_transition = (mask is not None and not resume and args.owod_phase == 'finetune'
                               and getattr(saved, 'owod_phase', None) == 'increment')
    offset = getattr(args, 'discovery_pseudo_epoch_offset', 0)
    saved_offset = getattr(saved, 'discovery_pseudo_epoch_offset', 0)
    if resume:
        if (args.owod_phase == 'finetune' and getattr(saved, 'disable_finetune_pseudo_unknown', False)
                != getattr(args, 'disable_finetune_pseudo_unknown', False)):
            raise ValueError('Cannot change pseudo-unknown mining when resuming finetune')
        if getattr(saved, 'task2_protected_refill', False) != getattr(args, 'task2_protected_refill', False):
            raise ValueError('Cannot change Task 2 protected refill on resume')
        if getattr(saved, 'task2_refill_same_class_overlap', False) != getattr(args, 'task2_refill_same_class_overlap', False):
            raise ValueError('Cannot change Task 2 refill same-class overlap on resume')
        if getattr(saved, 'screen_tail_positive_ids', None) != getattr(args, 'screen_tail_positive_ids', None):
            raise ValueError('Cannot change the weighted increment class set on resume')
        for field in ('screen_double_current_positives', 'owod_fit_double_current_positives'):
            if getattr(saved, field, False) != getattr(args, field, False):
                raise ValueError('Cannot change matched new-class focal weighting on resume')
        if getattr(saved, 'screen_double_old_box_loss', False) != getattr(args, 'screen_double_old_box_loss', False):
            raise ValueError('Cannot change matched old-box weighting on resume')
        if getattr(saved, 'screen_double_previous_hard_negatives', False) != getattr(args, 'screen_double_previous_hard_negatives', False):
            raise ValueError('Cannot change previous-class hard-negative weighting on resume')
        if getattr(saved, 'screen_double_current_low_iou_boxes', False) != getattr(args, 'screen_double_current_low_iou_boxes', False):
            raise ValueError('Cannot change low-IoU current box weighting on resume')
        if getattr(saved, 'screen_annotated_distill', False) != getattr(args, 'screen_annotated_distill', False):
            raise ValueError('Cannot change annotation-supported distillation on resume')
        if offset != saved_offset:
            raise ValueError('Pseudo-supervision schedule differs from the checkpoint')
        if getattr(saved, 'class_embed_lr_mult', 1.) != getattr(args, 'class_embed_lr_mult', 1.):
            raise ValueError('Classifier LR multiplier differs from the checkpoint')
    elif offset and offset != checkpoint.get('epoch', -1) + 1:
        raise ValueError('Pseudo-supervision must continue from the increment endpoint')
    if bool(getattr(saved, 'initialization_audit', '')) != bool(getattr(args, 'initialization_audit', '')):
        raise ValueError('Cannot mix paired Task 1 diagnostic checkpoints and formal chains')
    if getattr(saved, 'screen_author_eval', False) != getattr(args, 'screen_author_eval', False):
        raise ValueError('Screen evaluation source changed')
    before, after = getattr(saved, 'instance_mode', 'legacy'), getattr(args, 'instance_mode', 'legacy')
    fork = (not resume and getattr(saved, 'owod_stage', None) == 0 and args.owod_stage == 1
            and args.owod_phase == 'increment' and before != 'legacy' and after != 'legacy')
    if (before != after and not fork) or getattr(saved, 'instance_settings', {}) != getattr(args,'instance_settings', {}):
        raise ValueError('Instance model, matching settings or training arm changed')
    shared_parent = bool(getattr(args, 'screen_branch_checkpoint_sha256', None))
    branching = (shared_parent and not resume and args.owod_stage == 1
                 and args.owod_phase == 'increment' and getattr(saved, 'owod_stage', None) == 0
                 and getattr(saved, 'owod_phase', None) == 'increment'
                 and not getattr(saved, 'graph_adapter_specs', []))
    protected_finetune = (from_masked_finetune_parent
                          and 'protected_decoder' in getattr(args, 'owod_fit_masked_finetune_protections', ()))
    if (not (branching or protected_finetune)
            and getattr(saved, 'decoder_bbox_lr_mult', 1.) != getattr(args, 'decoder_bbox_lr_mult', 1.)):
        raise ValueError('Decoder/bbox LR multiplier differs from the checkpoint')
    if shared_parent and (not getattr(args, 'owod_screening_sha256', None) or args.owod_stage != 1
                          or not getattr(args, 'owod_discovery', False)
                          or not getattr(args, 'graph_routed_adapter', False)):
        raise ValueError('Shared-parent branching is restricted to screening Task 2')
    if not branching:
        if getattr(saved, 'screen_sgd_pool', None) != getattr(args, 'screen_sgd_pool', None):
            raise ValueError('Cannot change the SGD exposure pool within a checkpoint chain')
        if getattr(saved, 'screen_exposure', '') != getattr(args, 'screen_exposure', ''):
            raise ValueError('Cannot change the exposure arm within a checkpoint chain')
        if bool(getattr(saved, 'screen_no_distill', False)) != bool(getattr(args, 'screen_no_distill', False)):
            raise ValueError('Checkpoint cannot change screen_no_distill within Task 2')
        for field in ('screen_branch_checkpoint_sha256', 'screen_branch_gnn_sha256'):
            if getattr(saved, field, None) != getattr(args, field, None):
                raise ValueError(f'Shared-parent checkpoint chain mismatch: {field}')
    elif (not args.pretrained or file_sha256(Path(args.pretrained)) != args.screen_branch_checkpoint_sha256
          or getattr(saved, 'seed', None) != args.seed):
        raise ValueError('Shared Task 1 checkpoint or seed mismatch')
    if not archived_parent and getattr(saved, 'owod_screening_sha256', None) != getattr(args, 'owod_screening_sha256', None):
        raise ValueError('Cannot mix screening and full benchmark checkpoints or different screening data')
    if (saved is None or getattr(saved, 'owod_manifest_sha256', None) != args.owod_manifest_sha256):
        raise ValueError('Checkpoint belongs to an old/custom/different benchmark manifest')
    if getattr(saved, 'owod_recipe', None) != args.owod_recipe:
        raise ValueError('Training recipe changed within the checkpoint chain')
    schedule = project_schedule(args)
    full_10plus3 = getattr(args, 'full_10plus3', False)
    gated_recipe = project_recipe(args)
    if project_recipe(saved) != gated_recipe:
        raise ValueError('Cannot mix G1-6-11, G1-5 and other checkpoint chains')
    if not archived_parent and full_10plus3 != getattr(saved, 'full_10plus3', False):
        raise ValueError('--full-10plus3 requires its own checkpoints')
    if (full_10plus3 or gated_recipe == 'g1_6_11') and not archived_parent:
        if getattr(args, 'panel_task2_drop8', False) != getattr(saved, 'panel_task2_drop8', False):
            raise ValueError('Cannot mix Task 2 LR comparison and original panel weights')
        if getattr(args, 'discovery_filter_teacher_old_pseudo', False) != getattr(saved, 'discovery_filter_teacher_old_pseudo', False):
            raise ValueError('Cannot mix Teacher old-box pseudo filter and unfiltered panel weights')
        if getattr(args, 'l2_fast_subset_sha256', None) != getattr(saved, 'l2_fast_subset_sha256', None):
            raise ValueError('Cannot mix L2-Fast subset and full panel weights')
        if resume and bool(getattr(args, 'teacher_completion', False)) != bool(getattr(saved, 'teacher_completion', False)):
            raise ValueError('Cannot change teacher_completion on resume')
        expected_epochs = saved.epochs if getattr(args, 'l2_fast_subset_sha256', None) else schedule.for_phase(saved.owod_phase)
        if (saved.epochs != expected_epochs or saved.seed != args.seed
                or not valid_10plus3_layout(panels, saved.world_size, saved.batch_size)
                or (saved.world_size, saved.batch_size) != (args.world_size, args.batch_size)):
            raise ValueError('Checkpoint training budget or GPU layout changed')
        if resume and saved.full_task1_balance != args.full_task1_balance:
            raise ValueError('Changed full-data proposal weights on resume')
    locked_discovery = bool(gated_recipe) or (full_10plus3 and args.owod_discovery)
    if gated_recipe and (
            getattr(saved, f'{gated_recipe}_schedule', None) != schedule.label
            or saved.epochs != schedule.for_phase(saved.owod_phase)):
        raise ValueError('Schedule mismatch. Resume checkpoints with their original checkout and plan.')
    if bool(getattr(saved, 'g1_6_bank', False)) != bool(getattr(args, 'g1_6_bank', False)):
        raise ValueError('G1-6 bank setting changed within the checkpoint chain')
    if bool(getattr(saved, 'activation_checkpointing', False)) != bool(getattr(args, 'activation_checkpointing', False)):
        raise ValueError('Activation checkpointing changed within the checkpoint chain')
    if bool(getattr(saved, 'owod_discovery', False)) != bool(getattr(args, 'owod_discovery', False)):
        raise ValueError('Cannot switch discovery architecture within the checkpoint chain')
    if getattr(args, 'owod_discovery', False):
        if getattr(saved, 'discovery_scoring', 'hierarchical') != getattr(args, 'discovery_scoring', 'hierarchical'):
            raise ValueError('Discovery checkpoint cannot change discovery_scoring')
        if getattr(saved, 'discovery_pseudo_ramp_epochs', 0) != getattr(args, 'discovery_pseudo_ramp_epochs', 0):
            raise ValueError('Discovery checkpoint cannot change discovery_pseudo_ramp_epochs')
        for field, default in (('discovery_objectness_loss', 'balanced-bce'),
                               ('discovery_pseudo_normalization', 'weight-sum'),
                               ('discovery_known_rank_coef', 0.),
                               ('discovery_duplicate_rank_coef', 0.),
                               ('discovery_feature_grad_scale', 1.),
                               ('discovery_background_negative', False),
                               ('discovery_saliency_top_points', None),
                               ('discovery_saliency_match_count', False),
                               ('screen_small_box_extent', False),
                               ('screen_small_box_quality_rank', False),
                               ('screen_coverage_rank', False),
                               ('screen_unknown_rank', False),
                               ('screen_matched_rank', False),
                               ('screen_detach_matched_objectness', False),
                               ('screen_proposal_size_weights', None),
                               ('screen_isolate_proposal_balance', False),
                               ('screen_level_alignment', False),
                               ('screen_within_class_rank', False),
                               ('screen_shortlist_localization', False),
                               ('screen_rank_feature_grad_scale', 1.),
                               ('screen_detach_rank_features', False)):
            if archived_parent and field in (
                    'screen_coverage_rank', 'screen_unknown_rank', 'screen_matched_rank',
                    'screen_detach_matched_objectness', 'screen_proposal_size_weights',
                    'screen_isolate_proposal_balance', 'screen_level_alignment',
                    'screen_within_class_rank', 'screen_detach_rank_features'):
                if getattr(args, field, default) != default:
                    raise ValueError('G1-6-11 ranking auxiliaries must end at Task 1')
                continue
            if field == 'discovery_known_rank_coef' and (from_masked_finetune_parent or (
                    masked_phase_transition and getattr(args, 'owod_fit_screened_parent', False)
                    and getattr(args, 'owod_fit_masked_finetune_protections', ()) == ['current_distill'])):
                continue
            if getattr(saved, field, default) != getattr(args, field, default):
                raise ValueError(f'Discovery checkpoint cannot change {field}')
        if (getattr(args, 'discovery_objectness_loss', 'balanced-bce') == 'focal'
                and getattr(saved, 'focal_alpha', .25) != getattr(args, 'focal_alpha', .25)):
            raise ValueError('Discovery checkpoint cannot change focal_alpha')
        for field in ('discovery_version', 'discovery_no_message',
                      'discovery_no_transfer', 'discovery_no_keep', 'discovery_capacity', 'discovery_min_support',
                      'discovery_transfer_threshold', 'discovery_warmup', 'discovery_top_k',
                      'discovery_saliency_threshold', 'discovery_consistency_threshold',
                      'distill_class_coef', 'distill_bbox_coef', 'distill_score_threshold', 'distill_max_queries'):
            if field == 'distill_class_coef' and (registered_adaptation or masked_phase_transition
                                                   or (from_fit_increment and distill_source)):
                continue
            if getattr(saved, field, None) != getattr(args, field, None):
                raise ValueError(f'Discovery checkpoint cannot change {field}')
    if bool(getattr(saved, 'graph_routed_adapter', False)) != bool(getattr(args, 'graph_routed_adapter', False)):
        raise ValueError('Cannot switch graph adapter method within the checkpoint chain')
    if getattr(args, 'graph_routed_adapter', False):
        for field, default in (('graph_risk_mode', 'learned'), ('graph_adapter_compute', 'loop')):
            if getattr(saved, field, default) != getattr(args, field, default):
                raise ValueError(f'Graph adapter checkpoint cannot change {field}')
        if not branching and getattr(saved, 'graph_routing', 'hard') != getattr(args, 'graph_routing', 'hard'):
            raise ValueError('Graph adapter checkpoint cannot change graph_routing')
        first_transition = locked_discovery and not resume and args.owod_stage == 1 and args.owod_phase == 'increment'
        if (not branching and not registered_adaptation and not first_transition
                and getattr(saved, 'graph_localization', 'frozen') != getattr(args, 'graph_localization', 'frozen')):
            raise ValueError('Graph adapter checkpoint cannot change graph_localization')
        for field in ('graph_adapter_rank', 'graph_adapter_last_n', 'graph_risk_beta',
                      'graph_route_loss_coef', 'graph_sketch_max_images'):
            if getattr(saved, field, None) != getattr(args, field, None):
                raise ValueError(f'Graph adapter checkpoint cannot change {field}')
        specs = getattr(saved, 'graph_adapter_specs', [])
        if len(specs) != saved.owod_stage:
            raise ValueError('Graph checkpoint has an incomplete persistent adapter bank')
        if panels:
            from tools.owod.training_panels import source_manifest
            manifest = source_manifest(Path(args.owod_manifest))
        else:
            manifest, _ = stage_files(Path(args.owod_manifest), saved.owod_stage)
        for index, spec in enumerate(specs, start=1):
            record = manifest['stages'][index]
            old = set(record['active_classes']) - set(record['classes'])
            current = mask['visible_current'] if mask is not None and index == 1 else record['classes']
            if (spec['stage'] != index or set(spec['class_ids']) != set(current)
                    or set(spec['old_ids']) != old
                    or spec['rank'] != args.graph_adapter_rank
                    or spec['last_n'] != args.graph_adapter_last_n
                    or spec['risk_beta'] != args.graph_risk_beta
                    or spec.get('risk_mode', 'learned') != getattr(args, 'graph_risk_mode', 'learned')
                    or spec.get('compute', 'loop') != getattr(args, 'graph_adapter_compute', 'loop')
                    or spec.get('routing', 'hard') != getattr(args, 'graph_routing', 'hard')):
                raise ValueError('Graph checkpoint adapter layout differs from the official task chain')
            if spec.get('risk_mode') == 'disabled' and (
                    spec.get('gnn_sha256') is not None
                    or spec.get('score_semantics') != 'disabled_no_interference_controller'
                    or any(value != 0 for row in spec['risk'] for value in row)):
                raise ValueError('Disabled risk checkpoint contains learned controller state')
    stage = args.owod_stage if resume or args.owod_phase == 'finetune' else args.owod_stage - 1
    phase = args.owod_phase if resume else ('increment' if args.owod_phase == 'finetune'
                                          or stage == 0 else 'finetune')
    if getattr(saved, 'owod_stage', None) != stage or getattr(saved, 'owod_phase', None) != phase:
        raise ValueError(f'Expected checkpoint from stage_{stage}/{phase}')
    if not resume and checkpoint.get('epoch') != getattr(saved, 'epochs', 0) - 1:
        raise ValueError('Stage transition requires the completed preceding phase checkpoint')
    if getattr(saved, 'backbone_weights_sha256', None) != getattr(args, 'backbone_weights_sha256', None):
        raise ValueError('Backbone pretraining changed within the checkpoint chain')
    if resume:
        if getattr(args, 'initialization_audit', ''):
            proof = read_json(Path(args.initialization_audit))
            if getattr(saved, 'initialization_sha256', None) != proof['model_sha256']:
                raise ValueError('Checkpoint differs from paired initialization proof')
        for field in ('epochs', 'lr', 'lr_backbone', 'lr_drop', 'batch_size', 'weight_decay',
                      'seed', 'sgd', 'backbone', 'num_classes', 'num_queries', 'world_size'):
            if getattr(saved, field, None) != getattr(args, field, None):
                raise ValueError(f'Strict benchmark resume cannot change {field}')
