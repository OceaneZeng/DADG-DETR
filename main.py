# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------


import argparse
import copy
import datetime
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import datasets
import util.misc as utils
import datasets.samplers as samplers
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch
from models import build_model
from models.graph_local import (freeze_for_class_ids, inject_decoder_lora,
                                merge_decoder_lora)
from util.checkpoint import matching_state_dict
from util.training_runtime import loader_worker_options, training_epoch_limit, write_training_status
from util.runtime_profile import RuntimeProfile
from util.experiment_log import (archive_log_file, experiment_log_path,
                                 prepare_log_file, start_file_logging,
                                 stop_file_logging)
from models.owod_detector import detector_profile_dict
from tools.owod.strict_setting import configure_run, project_schedule, valid_10plus3_layout, validate_checkpoint


def load_local_checkpoint(path):
    """Load a trusted local checkpoint across PyTorch 2.4+ releases."""
    safe_globals = getattr(torch.serialization, 'safe_globals', None)
    if safe_globals is None:
        # PyTorch 2.4 lacks safe_globals. These are local experiment or
        # official model-zoo checkpoints, whose provenance is controlled here.
        return torch.load(path, map_location='cpu', weights_only=False)
    with safe_globals([argparse.Namespace]):
        return torch.load(path, map_location='cpu', weights_only=True)


def scale_decoder_bbox_lr(model, groups, multiplier):
    from models.graph_local.lora import decoder_bbox_parameters

    selected = set(decoder_bbox_parameters(model))
    scaled_groups = []
    for group in groups:
        dense = [parameter for parameter in group['params'] if parameter in selected]
        if dense:
            group['params'] = [parameter for parameter in group['params'] if parameter not in selected]
            scaled_groups.append({**group, 'params': dense, 'lr': group['lr'] * multiplier})
    return groups + scaled_groups


def get_args_parser():
    parser = argparse.ArgumentParser('Deformable DETR Detector', add_help=False)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--lr_backbone_names', default=["backbone.0"], type=str, nargs='+')
    parser.add_argument('--lr_backbone', default=2e-5, type=float)
    parser.add_argument('--lr_linear_proj_names', default=['reference_points', 'sampling_offsets'], type=str, nargs='+')
    parser.add_argument('--lr_linear_proj_mult', default=0.1, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--activation-checkpointing', action='store_true',
                        help='recompute encoder activations in backward to reduce peak memory')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--pause-after-epochs', default=0, type=int,
                        help='Pause full-data control/discovery Task 1 at this completed epoch count; 0 runs the full schedule')
    parser.add_argument('--lr_drop', default=40, type=int)
    parser.add_argument('--lr_drop_epochs', default=None, type=int, nargs='+')
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')


    parser.add_argument('--sgd', action='store_true')

    # Variants of Deformable DETR
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--two_stage', default=False, action='store_true')
    parser.add_argument('--with_tree', action='store_true',
                        help='Enable the experimental Tree-DETR EE-0 flat-tree losses and adapters')
    parser.add_argument('--paper-baseline', choices=('ow-detr', 'prob', 'owobj', 'cat', 'ew-detr'), default=None)
    parser.add_argument('--ow-pseudo-warmup', type=int, default=9)
    parser.add_argument('--ow-top-unknown', type=int, default=5)
    parser.add_argument('--ew-rank', type=int, default=16)
    parser.add_argument('--ew-current-samples', type=int, default=0)
    parser.add_argument('--ew-previous-samples', type=int, default=0)
    parser.add_argument('--cat-proposals', default='',
                        help='Selective-search proposal database generated by prepare_cat_proposals.py')
    parser.add_argument('--cat-loss-memory', type=int, default=100)
    parser.add_argument('--cat-recent-window', type=int, default=20)
    parser.add_argument('--cat-start-iteration', type=int, default=100)
    parser.add_argument('--cat-update-interval', type=int, default=100)
    parser.add_argument('--cat-positive-momentum', type=float, default=0.01)
    parser.add_argument('--cat-negative-momentum', type=float, default=0.01)
    parser.add_argument('--prob-objectness-coef', type=float, default=8e-4,
                        help='PROB/OWOBJ objectness likelihood loss coefficient')
    parser.add_argument('--prob-objectness-temperature', type=float, default=1.3,
                        help='Temperature used to convert PROB energy into detection confidence')
    parser.add_argument('--owobj-sketch-sigma', type=float, default=1.0,
                        help='Gaussian sketch noise used by the local OWOBJ port')
    parser.add_argument('--owobj-energy-coef', type=float, default=0.1,
                        help='OWOBJ energy-margin loss coefficient')

    parser.add_argument('--owod-manifest', default='',
                        help='S-OWODB/M-OWODB split manifest used for this run')
    parser.add_argument('--instance-mode', choices=('legacy','matched','shuffled','off'), default='legacy')
    parser.add_argument('--expanded-instance-bank', action='store_true',
                        help='Scan 4096 parent images and retain up to 32 slots of 8 representatives')
    parser.add_argument('--instance-cache', default='', help='Shared frozen-parent retrieval cache')
    parser.add_argument('--screen-author-eval', action='store_true',
                        help='Evaluate a diagnostic training subset on the full author test set')
    parser.add_argument('--screen-small-box-extent', action='store_true',
                        help='Supervise neighboring width and height on released small boxes in Task 1 screening')
    parser.add_argument('--screen-small-box-quality-rank', action='store_true',
                        help='Rank accurate neighbors of released small boxes against the Task 1 encoder shortlist')
    parser.add_argument('--screen-detach-rank-features', action='store_true',
                        help='Update only the quality head from the auxiliary small-box ranking loss')
    parser.add_argument('--screen-rank-feature-grad-scale', type=float, default=1.,
                        help='Scale the auxiliary small-box ranking gradient into Task 1 encoder features')
    parser.add_argument('--training-panels', nargs=2, metavar=('SEAL', 'SHA256'),
                        help='Pinned training-only 10+3 panels, never author evaluation')
    parser.add_argument('--owod-screening', default='',
                        help='Verified training-only diagnostic selection; not an official benchmark run')
    parser.add_argument('--owod-fit-diagnostic', nargs=2, metavar=('PLAN', 'SHA256'),
                        help='Registered M Task 2 fit-only control with separate endpoint scoring')
    parser.add_argument('--screen-branch-checkpoint', default='',
                        help='Pinned common Task 1 parent for a diagnostic Task 2 comparison only')
    parser.add_argument('--screen-no-distill', action='store_true',
                        help='Disable only old-class output distillation in a shared-parent Task 2 diagnostic')
    parser.add_argument('--screen-sgd-pool', nargs=2, metavar=('PATH', 'SHA256'),
                        help='second increment image pool for alternating SGD on the original diagnostic parent')
    parser.add_argument('--screen-exposure', choices=('repeat', 'alternate'), default='',
                        help='Task 2 diagnostic SGD over one registered half or alternating equal halves')
    parser.add_argument('--owod-stage', default=None, type=int,
                        help='Stage index in --owod-manifest, recorded in run metadata')
    parser.add_argument('--owod-phase', choices=('increment', 'finetune'), default='increment')
    parser.add_argument('--owod-recipe', choices=('ore-paper', 'ow-detr-paper'), default=None)
    parser.add_argument('--g1-5', action='store_true', help='Use G1-5 (default schedule: formal 50+20)')
    parser.add_argument('--g1-6-11', action='store_true', default=argparse.SUPPRESS,
                        help='Use G1-6-11 Task 1 and inherited G1-5 later phases (default: formal 50+20)')
    parser.add_argument('--compressed-10plus3', action='store_true', default=argparse.SUPPRESS,
                        help='Use 10+3. G1-6-11 records all four tasks. G1-5 keeps Task 1 and 2 score gates.')
    parser.add_argument('--ablation-50plus3', action='store_true', default=argparse.SUPPRESS,
                        help='With --g1-5 only: use the 50+3 finetuning ablation')
    parser.add_argument('--panel-task2-drop8', action='store_true',
                        help='M training panels only: compare Task 2 with an increment LR drop after epoch 8.')
    parser.add_argument('--full-10plus3', action='store_true',
                        help='Full-data G1-6-11 or control, 10 increment and 3 balanced epochs')
    parser.add_argument('--g1-6-bank', action='store_true',
                        help='G1-6-2 diagnostic: replay a persistent per-image pseudo-unknown bank in Task 1')
    parser.add_argument('--backbone-weights', default='',
                        help='Backbone-only pretraining weights; S-OWODB uses original DINO ResNet-50')
    parser.add_argument('--unknown-threshold', default=0.5, type=float,
                        help='Threshold used to mark post-processed predictions as unknown')
    parser.add_argument('--owod-known-class-ids', type=int, nargs='+', default=None,
                        help='Known category IDs for U-Recall/A-OSE/WI evaluation on full labels')
    parser.add_argument('--owod-previous-class-ids', type=int, nargs='+', default=None,
                        help='Previously learned category IDs for OWOD Previous AP50')
    parser.add_argument('--owod-current-class-ids', type=int, nargs='+', default=None,
                        help='Current-stage category IDs for OWOD Current AP50')
    parser.add_argument('--replay-sampling-fraction', default=0.0, type=float,
                        help='fixed fraction of each training epoch drawn from tagged replay images')
    parser.add_argument('--old-class-distillation', action='store_true',
                        help='preserve frozen previous-stage outputs on old classes')
    parser.add_argument('--distill-old-class-ids', type=int, nargs='+', default=None)
    parser.add_argument('--distill-class-coef', default=2.0, type=float)
    parser.add_argument('--distill-bbox-coef', default=5.0, type=float)
    parser.add_argument('--distill-score-threshold', default=0.3, type=float)
    parser.add_argument('--distill-max-queries', default=20, type=int)
    parser.add_argument('--screen-double-old-box-loss', action='store_true',
                        help='double L1 and GIoU on matched released old boxes during diagnostic balanced finetuning')
    parser.add_argument('--screen-double-current-low-iou-boxes', action='store_true',
                        help='double localization loss on released new-class matches with IoU at most 0.5')
    parser.add_argument('--screen-double-current-positives', action='store_true',
                        help='double only the matched new-class positive focal terms during diagnostic balanced finetuning')
    parser.add_argument('--screen-double-previous-hard-negatives', action='store_true',
                        help='double selected unmatched previous-class focal terms during diagnostic balanced finetuning')
    parser.add_argument('--screen-tail-positive-ids', type=int, nargs='+',
                        help='released new classes receiving double matched positive focal weight in diagnostic increment')
    parser.add_argument('--screen-annotated-distill', action='store_true',
                        help='Add one label-matched old teacher query on empty balanced finetuning images')
    parser.add_argument('--neighbor-scoped-lora', action='store_true',
                        help='train a temporary stage-level LoRA on the final decoder FFNs')
    parser.add_argument('--graph-routed-adapter', action='store_true',
                        help='persistent query-routed class adapters with GNN interference gates')
    parser.add_argument('--graph-gnn-checkpoint', default='')
    parser.add_argument('--graph-adapter-rank', type=int, default=8)
    parser.add_argument('--graph-adapter-last-n', type=int, default=2)
    parser.add_argument('--graph-risk-beta', type=float, default=2.0)
    parser.add_argument('--graph-risk-mode', choices=('learned', 'disabled'), default='learned',
                        help='Independent ablation: disabled skips GNN calibration/sketches and sets beta=0')
    parser.add_argument('--graph-adapter-compute', choices=('loop', 'batched'), default='loop',
                        help='Batched low-rank products for new runs; loop preserves legacy arithmetic')
    parser.add_argument('--graph-route-loss-coef', type=float, default=1.0)
    parser.add_argument('--graph-routing', choices=('hard', 'soft'), default='hard')
    parser.add_argument('--graph-localization', choices=('frozen', 'bbox-last', 'cross-attn-last', 'decoder-bbox',
                                                         'decoder-bbox-increment-quality', 'decoder-bbox-increment-encoder-ffn',
                                                         'decoder-bbox-increment-encoder',
                                                         'decoder-bbox-increment-encoder-only'),
                        default='frozen')
    parser.add_argument('--discovery-scoring', choices=('hierarchical', 'focal'), default='hierarchical')
    parser.add_argument('--discovery-filter-teacher-old-pseudo', action='store_true',
                        help='Exclude pseudo-unknown candidates overlapping high-confidence teacher old-class boxes')
    parser.add_argument('--discovery-filter-teacher-old-score', type=float, default=0.3)
    parser.add_argument('--discovery-filter-teacher-old-iou', type=float, default=0.3)
    parser.add_argument('--l2-fast-subset', default='',
                        help='JSON file pinning subsampled Task 2 increment_train/known annotations derived from sealed training panels')
    parser.add_argument('--l2-confirm-seal', nargs=2, metavar=('SEAL', 'SHA256'), default=argparse.SUPPRESS,
                        help='Joint M/S v2 seal for Task 2 on training panels (8000 increment, 1500 known, full memory, 10+3)')
    parser.add_argument('--task2-protected-refill', action='store_true',
                        help='Use one repeated Previous detection slot for unknown discovery in Task 2 finetune evaluation')
    parser.add_argument('--task2-refill-same-class-overlap', action='store_true',
                        help='Require a retained same-class box with IoU >= 0.70 before protected refill')
    parser.add_argument('--graph-sketch-max-images', type=int, default=12)
    parser.add_argument('--owod-discovery', action='store_true')
    parser.add_argument('--discovery-no-message', action='store_true',
                        help='capacity-matched affinity-graph ablation: self-loop context only')
    parser.add_argument('--discovery-no-transfer', action='store_true')
    parser.add_argument('--discovery-no-keep', action='store_true')
    parser.add_argument('--discovery-capacity', type=int, default=16)
    parser.add_argument('--discovery-min-support', type=float, default=3.)
    parser.add_argument('--discovery-transfer-threshold', type=float, default=.8)
    parser.add_argument('--discovery-warmup', type=int, default=1)
    parser.add_argument('--disable-finetune-pseudo-unknown', action='store_true',
                        help='Skip pseudo-unknown selection and replay only during balanced finetuning')
    parser.add_argument('--discovery-pseudo-epoch-offset', type=int, default=0,
                        help='Continue the increment pseudo-supervision schedule during finetuning')
    parser.add_argument('--discovery-pseudo-ramp-epochs', type=int, default=0,
                        help='Experimental v6: ramp pseudo loss contributions after warmup; 0 preserves v5')
    parser.add_argument('--discovery-objectness-loss', choices=('balanced-bce', 'focal'), default='balanced-bce',
                        help='Experimental v7 selected-slot focal loss; default preserves v5/v6')
    parser.add_argument('--discovery-pseudo-normalization', choices=('weight-sum', 'count'), default='weight-sum',
                        help='Experimental v7 count normalization preserves absolute pseudo confidence for novelty')
    parser.add_argument('--discovery-known-rank-coef', type=float, default=0.,
                        help='Experimental v8 matched-GT known/unknown score ranking loss coefficient')
    parser.add_argument('--discovery-duplicate-rank-coef', type=float, default=0.,
                        help='Task 1 screening coefficient for head-only novelty ranking on known duplicates')
    parser.add_argument('--discovery-feature-grad-scale', type=float, default=1.,
                        help='Experimental v8 discovery-graph input and pseudo box-consistency gradient scale')
    parser.add_argument('--discovery-background-negative', action='store_true',
                        help='Experimental v9: two-view trusted background also supervises novelty=0')
    parser.add_argument('--initialization-audit', default='',
                        help='Shared initialization proof for paired bounded Task 1 diagnostics')
    parser.add_argument('--discovery-top-k', type=int, default=5)
    parser.add_argument('--discovery-saliency-threshold', type=float, default=.65)
    parser.add_argument('--discovery-saliency-top-points', type=int, choices=range(1, 10), default=None,
                        help='Use the strongest N of nine local samples for the two EMA saliency gates')
    parser.add_argument('--discovery-saliency-match-count', action='store_true',
                        help='Use the original nine-point per-image pseudo-label count with the alternate saliency gates')
    parser.add_argument('--discovery-consistency-threshold', type=float, default=.5)
    parser.add_argument('--lora-rank', default=8, type=int)
    parser.add_argument('--lora-last-decoder-layers', default=2, type=int)
    parser.add_argument('--lora-train-detection-heads', action='store_true',
                        help='with LoRA, train full classification and box heads while keeping the feature extractor frozen')
    parser.add_argument('--trainable-class-ids', type=int, nargs='+', default=None,
                        help='classifier rows trained with LoRA unless --lora-train-detection-heads opens all rows')
    parser.add_argument('--graph-local-class-ids', type=int, nargs='+', default=None,
                        help='current and GNN-neighbor classes used by the local margin')
    parser.add_argument('--local-margin-coef', default=0.0, type=float)
    parser.add_argument('--local-margin', default=1.0, type=float)
    parser.add_argument('--off-neighborhood-basis', default='', type=str)
    parser.add_argument('--off-projection-coef', default=0.0, type=float)
    parser.add_argument('--teacher-completion', action='store_true',
                        help='complete missing old foreground with frozen-teacher pseudo labels')
    parser.add_argument('--teacher-old-class-ids', type=int, nargs='+', default=None)
    parser.add_argument('--teacher-score-threshold', default=0.5, type=float)
    parser.add_argument('--teacher-duplicate-iou', default=0.7, type=float)
    parser.add_argument('--teacher-ground-truth-iou', default=0.5, type=float)
    parser.add_argument('--teacher-max-per-image', default=20, type=int)

    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")

    # * Backbone
    parser.add_argument('--backbone', default='resnet50', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--no-pretrained-backbone', action='store_true',
                        help='initialize the backbone randomly')
    parser.add_argument('--num_classes', default=None, type=int,
                        help='Override the class count for a remapped lightweight dataset')
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float,
                        help="position / size * scale")
    parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')

    # * Transformer
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=1024, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=300, type=int,
                        help="Number of query slots")
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)

    # * Segmentation
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")

    # Loss
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")

    # * Matcher
    parser.add_argument('--set_cost_class', default=2, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")

    # * Loss coefficients
    parser.add_argument('--mask_loss_coef', default=1, type=float)
    parser.add_argument('--dice_loss_coef', default=1, type=float)
    parser.add_argument('--cls_loss_coef', default=2, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)
    parser.add_argument('--class_embed_lr_mult', default=1.0, type=float,
                        help='learning-rate multiplier for a newly initialized classifier')
    parser.add_argument('--decoder-bbox-lr-mult', default=1.0, type=float,
                        help='scale the base decoder and bbox learning rates in the decoder-bbox diagnostic')
    # dataset parameters
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', default='./data/coco', type=str)
    parser.add_argument('--coco_panoptic_path', type=str)
    parser.add_argument('--remove_difficult', action='store_true')

    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--pretrained', default='',
                        help='load model weights only and start a fresh optimizer/schedule')
    parser.add_argument('--reset-classifier', action='store_true',
                        help='when loading --pretrained, discard all classifier rows to avoid future-class leakage')
    parser.add_argument('--train-ann', default='',
                        help='override the COCO training annotation JSON (supports incremental splits)')
    parser.add_argument('--val-ann', default='',
                        help='override the COCO validation annotation JSON (supports incremental splits)')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--skip-eval', action='store_true',
                        help='skip validation during training; useful when DDP COCO gather is unstable')
    parser.add_argument('--eval_interval', default=1, type=int,
                        help='evaluate every N epochs; the final epoch is always evaluated')
    parser.add_argument('--print-freq', default=100, type=int,
                        help='training progress lines are printed every N iterations')
    parser.add_argument('--eval-print-freq', default=100, type=int,
                        help='evaluation progress lines are printed every N iterations')
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--cache_mode', default=False, action='store_true', help='whether to cache images on memory')
    parser.add_argument('--lightweight', action='store_true',
                        help='Use 256-384 px image scales for feasibility experiments')
    parser.add_argument('--no-augmentation', action='store_true',
                        help='Use the validation resize for training; only for overfit diagnostics')
    parser.add_argument('--no-random-crop', action='store_true',
                        help='Keep flips and multi-scale resize but disable the COCO random-crop branch')

    parser.add_argument('--log-file', default='', type=str,
                        help='Human-readable log; relative paths are placed under output_dir')
    parser.add_argument('--no-file-log', action='store_true',
                        help='Disable the rank-0 human-readable experiment log')
    parser.add_argument('--profile-runtime-steps', type=int, default=0,
                        help='Profile this many batches in the first executed epoch; 0 disables profiling')
    parser.add_argument('--profile-runtime-warmup', type=int, default=20,
                        help='Unrecorded profiler warmup batches; profiling never shortens training')

    return parser


def main(args, *, bbox_observer=None, bbox_observer_factory=None):
    if (bbox_observer is not None or bbox_observer_factory is not None) and not args.eval:
        raise ValueError('The bbox observer requires evaluation mode')
    if bbox_observer is not None and bbox_observer_factory is not None:
        raise ValueError('Provide either a bbox observer or its factory')
    configure_run(args)
    diagnostic_extension = getattr(args, 'm_task2_rank_diagnostic_sha256', None)
    if diagnostic_extension and (not getattr(args, 'owod_fit_diagnostic_sha256', None) or args.owod_stage != 1
                                 or args.owod_phase != 'increment' or not args.resume or not args.skip_eval):
        raise ValueError('The M Task 2 rank diagnostic requires an increment fit-only checkpoint')
    if getattr(args, 'profile_runtime_steps', 0) < 0 or getattr(args, 'profile_runtime_warmup', 20) < 0:
        raise ValueError('Runtime profile steps and warmup must be nonnegative')
    if args.paper_baseline == 'ew-detr' and (args.ew_current_samples <= 0 or args.ew_previous_samples < 0):
        raise ValueError('EW-DETR requires positive current and nonnegative previous sample counts')
    if args.paper_baseline == 'cat' and not Path(args.cat_proposals).is_file():
        raise ValueError('CAT requires an existing --cat-proposals file')
    utils.init_distributed_mode(args)
    registered_schedule = project_schedule(args) is not None
    if registered_schedule:
        args.world_size = utils.get_world_size()
        if not valid_10plus3_layout(getattr(args, 'training_panels', None), args.world_size, args.batch_size):
            raise ValueError('Unexpected world size or batch size for the registered OWOD plan')
    args.training_runtime = {
        'version': 3, 'worker_start_method': 'spawn' if args.num_workers > 0 else 'none',
        'persistent_workers': False, 'checkpoint_save': 'atomic-replace',
        'discovery_evidence': 'rank-ordered-tensors' if args.owod_discovery else 'not-used',
        'ema': 'foreach-mul-add' if args.owod_discovery else 'not-used',
        'discovery_warmup_forward': 'skip-unused' if args.owod_discovery else 'not-used',
        'adapter_activity': 'single-host-read' if args.graph_routed_adapter else 'not-used',
        'teacher_outputs': 'purpose-specific-final-heads',
        'adapter_compute': getattr(args, 'graph_adapter_compute', 'loop'),
        'graph_risk_mode': getattr(args, 'graph_risk_mode', 'learned'),
    }
    file_log_state = start_file_logging(args, utils.is_main_process())
    if utils.is_main_process() and args.output_dir:
        run_config = vars(args).copy()
        profile = ({'method': args.paper_baseline, 'implementation': 'controlled_adaptation',
                    'paper_comparable': False} if args.paper_baseline else detector_profile_dict())
        if args.owod_discovery:
            profile = {'method': 'discovery', 'unknown_score': 'objectness * novelty',
                       'known_score': ('objectness * (1 - novelty) * softmax(known_logits)'
                                       if args.discovery_scoring == 'hierarchical' else
                                       'objectness * sigmoid(known_logits)'),
                       'known_supervision': 'dense released-class focal loss; one-to-one matching',
                       'discovery_supervision': ('dense selected-proposal objectness/router; foreground novelty'
                           + (' plus two-view trusted background negatives' if args.discovery_background_negative else '')),
                       'discovery_version': args.discovery_version,
                       'pseudo_ramp_epochs': args.discovery_pseudo_ramp_epochs,
                       'pseudo_epoch_offset': args.discovery_pseudo_epoch_offset,
                       'objectness_loss': args.discovery_objectness_loss,
                       'objectness_focal_alpha': args.focal_alpha if args.discovery_objectness_loss == 'focal' else None,
                       'objectness_focal_gamma': 2 if args.discovery_objectness_loss == 'focal' else None,
                       'pseudo_normalization': args.discovery_pseudo_normalization,
                       'known_rank_coef': args.discovery_known_rank_coef,
                       'feature_grad_scale': args.discovery_feature_grad_scale,
                       'background_negative': args.discovery_background_negative,
                       'saliency_top_points': args.discovery_saliency_top_points,
                       'saliency_match_count': args.discovery_saliency_match_count,
                       'implementation': 'project_research_method', 'paper_baseline': False}
            if args.discovery_duplicate_rank_coef:
                profile['duplicate_rank_coef'] = args.discovery_duplicate_rank_coef
        elif getattr(args, 'control_postprocess_version', None):
            profile = {'method': 'supervised-control', 'unknown_score': 'none; no unknown predictions',
                       'postprocess_version': args.control_postprocess_version,
                       'implementation': 'project_control', 'paper_baseline': False}
        run_config.update({'owod_detector_profile': profile})
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        run_id = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        history_path = Path(args.output_dir) / 'run_history' / f'{run_id}.json'
        history_path.parent.mkdir(parents=True, exist_ok=True)
        for config_path in (Path(args.output_dir) / 'run_config.json', history_path):
            with config_path.open('w', encoding='utf-8') as handle:
                json.dump(run_config, handle, indent=2, sort_keys=True, default=str)
        print('OWOD detector profile:', json.dumps(profile, sort_keys=True))
    print("git:\n  {}\n".format(utils.get_sha()))

    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"
    print(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Keep the original detector path as the default.  The opt-in tree path is
    # currently the EE-0 flat-tree control, not an automatically induced tree.
    epoch_state = {'value': args.start_epoch}
    tree_head = None
    if args.owod_discovery:
        from models.graph_local.discovery import build as build_discovery
        model, criterion, postprocessors = build_discovery(args)
    elif args.paper_baseline:
        from models.paper_baselines import build as build_paper_baseline
        model, criterion, postprocessors = build_paper_baseline(args)
        print('Controlled paper adaptation:', args.paper_baseline)
    elif args.with_tree:
        from models.tree import build_tree
        model, criterion, postprocessors, tree_head = build_tree(
            args, epoch_getter=lambda: epoch_state['value'])
        print('Tree-DETR enabled: EE-0 flat two-level tree with reserved-gap losses.')
    else:
        model, criterion, postprocessors = build_model(args)
    model.to(device)
    criterion.to(device)
    if getattr(args, 'g1_6_bank', False) and (not args.owod_discovery or utils.get_world_size() != 1):
        raise ValueError('The G1-6 bank needs the discovery criterion and a single process')

    model_without_ddp = model
    teacher_model = None
    classifier_hook_handles = []
    off_neighborhood_basis = None
    output_dir = Path(args.output_dir)

    if args.neighbor_scoped_lora and args.with_tree:
        raise ValueError('--neighbor-scoped-lora currently requires the Deformable DETR path')
    if args.neighbor_scoped_lora and not args.trainable_class_ids:
        raise ValueError('--neighbor-scoped-lora requires --trainable-class-ids')
    if args.lora_train_detection_heads and not args.neighbor_scoped_lora:
        raise ValueError('--lora-train-detection-heads requires --neighbor-scoped-lora')
    if args.local_margin_coef > 0 and not args.graph_local_class_ids:
        raise ValueError('--local-margin-coef requires --graph-local-class-ids')
    if args.off_projection_coef > 0 and not args.neighbor_scoped_lora:
        raise ValueError('--off-projection-coef requires --neighbor-scoped-lora')
    if args.off_projection_coef > 0 and not args.off_neighborhood_basis:
        raise ValueError('--off-projection-coef requires --off-neighborhood-basis')
    if args.teacher_completion and not args.teacher_old_class_ids:
        raise ValueError('--teacher-completion requires --teacher-old-class-ids')

    if args.frozen_weights is not None:
        checkpoint = load_local_checkpoint(args.frozen_weights)
        model_without_ddp.detr.load_state_dict(checkpoint['model'])

    # Load the previous-stage detector while it still has the plain Deformable
    # DETR module structure. The frozen teacher must not contain current-stage
    # LoRA factors or weights restored from an interrupted current-stage run.
    graph_source = None
    if args.graph_routed_adapter:
        from models.graph_local.routed_adapter import install_specs
        graph_path = args.resume or args.pretrained
        args.graph_adapter_specs = []
        if graph_path:
            graph_source = load_local_checkpoint(graph_path)
            validate_checkpoint(args, graph_source, resume=bool(args.resume))
            args.graph_adapter_specs = copy.deepcopy(getattr(graph_source['args'], 'graph_adapter_specs', []))
            install_specs(model_without_ddp, args.graph_adapter_specs)
            model_without_ddp.load_state_dict(graph_source['model'], strict=True)

    if args.pretrained and not args.graph_routed_adapter:
        checkpoint = load_local_checkpoint(args.pretrained)
        validate_checkpoint(args, checkpoint)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        if args.paper_baseline:
            source_args = checkpoint.get('args')
            if getattr(source_args, 'paper_baseline', None) != args.paper_baseline:
                raise ValueError('Baseline stage transitions must use their own checkpoint chain')
            expected_stage = args.owod_stage if args.owod_phase == 'finetune' else args.owod_stage - 1
            if getattr(source_args, 'owod_stage', -2) != expected_stage:
                raise ValueError('Baseline checkpoint is not from the immediately previous stage')
            if args.paper_baseline == 'ew-detr' and not checkpoint.get('ew_consolidated'):
                raise ValueError('EW stage transitions require a consolidated checkpoint')
            model_without_ddp.load_state_dict(state_dict, strict=True)
        compatible, skipped = matching_state_dict(model_without_ddp, state_dict)
        if getattr(args, 'reset_classifier', False):
            classifier_keys = tuple(key for key in compatible
                                    if key.startswith('class_embed.') or
                                    key.startswith('transformer.decoder.class_embed.'))
            for key in classifier_keys:
                del compatible[key]
            print(f'Discarded {len(classifier_keys)} pretrained classifier tensors.')
        missing_keys, unexpected_keys = model_without_ddp.load_state_dict(compatible, strict=False)
        print(f'Loaded {len(compatible)} shape-compatible pretrained tensors only; skipped={skipped}.')
        if missing_keys:
            print('Missing Keys: {}'.format(missing_keys))
        if unexpected_keys:
            print('Unexpected Keys: {}'.format(unexpected_keys))

    teacher_required = args.teacher_completion or args.old_class_distillation
    if teacher_required:
        if not args.pretrained:
            raise ValueError('teacher completion/distillation requires --pretrained')
        if args.old_class_distillation and not args.distill_old_class_ids:
            raise ValueError('--old-class-distillation requires --distill-old-class-ids')
        if args.graph_routed_adapter:
            from tools.owod.gnn_calibration import load_detector
            teacher_model, _ = load_detector(args, Path(args.pretrained), device)
        else:
            teacher_model = copy.deepcopy(model_without_ddp).to(device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)
        print('Enabled frozen previous-stage teacher:', json.dumps({
            'completion_classes': args.teacher_old_class_ids or [],
            'distillation_classes': args.distill_old_class_ids or [],
        }, sort_keys=True))

    if args.graph_routed_adapter and args.owod_stage > 0:
        from models.graph_local.routed_adapter import append_stage, configure_trainable
        if not args.resume and args.owod_phase == 'increment':
            from tools.owod.graph_adaptation import build_stage_spec
            spec = build_stage_spec(model_without_ddp, criterion, args, args.pretrained)
            append_stage(model_without_ddp, spec)
            if args.owod_discovery:
                from tools.owod.graph_adaptation import collect_promotion_features
                means, route_means = collect_promotion_features(model_without_ddp, criterion, args)
                model_without_ddp.promote(means, spec, route_means)
                if args.instance_mode != 'legacy':
                    from models.graph_local.instance_transfer import stage_evidence
                    parent = teacher_model
                    if parent is None:
                        from tools.owod.gnn_calibration import load_detector
                        parent, _ = load_detector(args, Path(args.pretrained), device)
                    spec['instances'] = stage_evidence(parent, criterion, args, graph_source, spec)
                    del parent
            args.graph_adapter_specs.append(spec)
        classifier_hook_handles = configure_trainable(
            model_without_ddp, args.owod_current_class_ids, args.owod_known_class_ids,
            finetune=args.owod_phase == 'finetune', localization=args.graph_localization)
        criterion.weight_dict['loss_adapter_route'] = args.graph_route_loss_coef
        if args.instance_mode != 'legacy':
            from models.graph_local.instance_transfer import configure_targets
            layout = args.graph_adapter_specs[-1]
            evidence = layout['instances']
            swapped = configure_targets(criterion, evidence, args.instance_mode)
            layout['alignment_summary'] = dict(accepted=evidence['accepted'],
                classes=evidence['accepted_classes'], localized=evidence['localized'],
                applied=len(criterion.instance_targets), shuffled_across_slots=swapped)
            print('Instance alignment:', layout['alignment_summary'], flush=True)
        else:
            print('Graph-routed adapter layout:', json.dumps(args.graph_adapter_specs, sort_keys=True))

    if args.owod_discovery:
        model_without_ddp.train_discovery()

    if args.graph_routed_adapter and utils.is_main_process() and args.output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / 'graph_adapter_config.json').open('w', encoding='utf-8') as handle:
            json.dump({'method': ('query-routed-class-adapters-no-interference-controller'
                                 if getattr(args, 'graph_risk_mode', 'learned') == 'disabled'
                                 else 'graph-risk-routed-class-adapters'),
                       'task1': 'dense bootstrap', 'specs': args.graph_adapter_specs,
                       'risk_mode': getattr(args, 'graph_risk_mode', 'learned'),
                       'adapter_compute': getattr(args, 'graph_adapter_compute', 'loop'),
                       'route_loss_coef': args.graph_route_loss_coef,
                       'phase': args.owod_phase}, handle, indent=2)

    if args.neighbor_scoped_lora:
        wrappers = inject_decoder_lora(
            model_without_ddp, rank=args.lora_rank,
            last_n=args.lora_last_decoder_layers)
        classifier_hook_handles, _trainable = freeze_for_class_ids(
            model_without_ddp, args.trainable_class_ids,
            train_detection_heads=args.lora_train_detection_heads)
        print('Enabled neighbor-scoped stage LoRA:', json.dumps({
            'rank': args.lora_rank,
            'decoder_layers': args.lora_last_decoder_layers,
            'wrapped_linears': len(wrappers),
            'trainable_class_ids': sorted(set(args.trainable_class_ids)),
            'classifier_update_scope': ('all_rows' if args.lora_train_detection_heads
                                        else 'trainable_class_ids'),
            'box_head_trainable': args.lora_train_detection_heads,
            'graph_local_class_ids': sorted(set(args.graph_local_class_ids or [])),
        }, sort_keys=True))
        if args.lora_train_detection_heads:
            print('D3 trainable parameters:', json.dumps([
                name for name, parameter in model_without_ddp.named_parameters()
                if parameter.requires_grad]))

    if args.off_neighborhood_basis:
        off_neighborhood_basis = load_local_checkpoint(args.off_neighborhood_basis)
        if isinstance(off_neighborhood_basis, dict):
            off_neighborhood_basis = off_neighborhood_basis['basis']
        if not torch.is_tensor(off_neighborhood_basis):
            raise ValueError('--off-neighborhood-basis must contain a tensor or a basis entry')
        off_neighborhood_basis = off_neighborhood_basis.to(device)
        print('Loaded off-neighborhood basis:', tuple(off_neighborhood_basis.shape))

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of trainable params:', n_parameters)
    report_screen_diagnostics = args.screen_author_eval and args.owod_stage > 0 and args.instance_mode != 'legacy'
    if args.lr_backbone == 0 and not args.with_tree:
        detector = model_without_ddp.detr if hasattr(model_without_ddp, 'detr') else model_without_ddp
        backbone_trainable = sum(p.numel() for p in detector.backbone.parameters() if p.requires_grad)
        if backbone_trainable:
            raise ValueError('lr_backbone=0 must freeze every backbone parameter')
        print('Frozen-backbone update policy:', json.dumps({
            'backbone_trainable_parameters': backbone_trainable,
            'non_backbone_trainable_parameters': n_parameters,
            'lora_enabled': args.neighbor_scoped_lora,
        }, sort_keys=True))

    train_args = args
    alternate_sgd = bool(getattr(args, 'screen_sgd_pool', None)) and args.owod_phase == 'increment'
    if alternate_sgd:
        from tools.owod.protocol import read_json, stage_files
        from tools.owod.screening_data import source_ids
        first_pool = source_ids(read_json(Path(args.train_ann)))
        second_pool = read_json(Path(args.screen_sgd_pool[0]))
        screen = read_json(Path(args.owod_screening))
        manifest, official = stage_files(Path(args.owod_manifest), args.owod_stage)
        reserved = set(screen['heldout_source_ids']) | set(manifest['evaluation']['image_source_ids'])
        if set(second_pool) & reserved:
            raise ValueError('Alternate SGD images overlap the evaluation')
        train_args = copy.copy(args)
        train_args.train_ann = str(official['increment_train'])
    dataset_train = build_dataset(image_set='train', args=train_args)
    dataset_val = build_dataset(image_set='val', args=args)
    if args.paper_baseline:
        allowed = set(args.owod_current_class_ids if args.paper_baseline == 'ew-detr'
                      else args.owod_known_class_ids)
        observed = {ann['category_id'] for ann in dataset_train.coco.anns.values()}
        if not observed.issubset(allowed):
            raise ValueError('Baseline training annotation contains disallowed class supervision')

    replay_indices = [
        index for index, image_id in enumerate(getattr(dataset_train, 'ids', []))
        if bool(dataset_train.coco.imgs[int(image_id)].get('owod_replay', False))
    ]
    if args.replay_sampling_fraction > 0:
        sampler_train = samplers.ReplayBalancedSampler(
            dataset_train, replay_indices,
            replay_fraction=args.replay_sampling_fraction,
            num_replicas=utils.get_world_size(), rank=utils.get_rank(), seed=args.seed)
        print('Balanced replay sampler:', json.dumps({
            'tagged_replay_images': len(replay_indices),
            'current_images': len(dataset_train) - len(replay_indices),
            'requested_fraction': args.replay_sampling_fraction,
            'samples_per_rank': len(sampler_train),
            'replay_samples_per_rank': sampler_train.replay_per_rank,
        }, sort_keys=True))
        if args.distributed:
            sampler_val = samplers.DistributedSampler(dataset_val, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    elif args.distributed:
        if args.cache_mode:
            sampler_train = samplers.NodeDistributedSampler(dataset_train)
            sampler_val = samplers.NodeDistributedSampler(dataset_val, shuffle=False)
        else:
            sampler_train = samplers.DistributedSampler(dataset_train)
            sampler_val = samplers.DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if alternate_sgd:
        sampler_train = samplers.ExposureSampler(dataset_train, first_pool, 'alternate', utils.get_world_size(),
                                                  utils.get_rank(), second_names=second_pool)
    elif getattr(args, 'screen_exposure', '') and args.owod_phase == 'increment':
        from tools.owod.protocol import read_json
        first = read_json(Path(args.owod_screening))['exposure_first_source_ids']
        sampler_train = samplers.ExposureSampler(dataset_train, first, args.screen_exposure,
                                                  utils.get_world_size(), utils.get_rank())
    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers,
                                   pin_memory=True, **loader_worker_options(args.num_workers))
    data_loader_val = DataLoader(dataset_val, args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers,
                                 pin_memory=True, **loader_worker_options(args.num_workers))
    if getattr(args, 'profile_runtime_steps', 0) and len(data_loader_train) < (
            args.profile_runtime_steps + args.profile_runtime_warmup):
        raise ValueError('Runtime profile window exceeds the training epoch; reduce steps/warmup')

    # lr_backbone_names = ["backbone.0", "backbone.neck", "input_proj", "transformer.encoder"]
    def match_name_keywords(n, name_keywords):
        out = False
        for b in name_keywords:
            if b in n:
                out = True
                break
        return out

    class_head_names = ['class_embed']
    param_dicts = [
        {
            "params":
                [p for n, p in model_without_ddp.named_parameters()
                 if not match_name_keywords(n, args.lr_backbone_names)
                 and not match_name_keywords(n, args.lr_linear_proj_names)
                 and not match_name_keywords(n, class_head_names) and p.requires_grad],
            "lr": args.lr,
        },
        {
            "params": [p for n, p in model_without_ddp.named_parameters() if match_name_keywords(n, args.lr_backbone_names) and p.requires_grad],
            "lr": args.lr_backbone,
        },
        {
            "params": [p for n, p in model_without_ddp.named_parameters() if match_name_keywords(n, args.lr_linear_proj_names) and p.requires_grad],
            "lr": args.lr * args.lr_linear_proj_mult,
        },
        {
            "params": [p for n, p in model_without_ddp.named_parameters()
                       if match_name_keywords(n, class_head_names) and p.requires_grad],
            "lr": args.lr * args.class_embed_lr_mult,
            # Zero decay protects masked rows. Keep the same classifier decay
            # for the full-head LoRA diagnostic to isolate update scope.
            "weight_decay": 0.0 if (args.neighbor_scoped_lora or
                                     (args.graph_routed_adapter and args.owod_stage > 0)) else args.weight_decay,
        }
    ]
    decoder_bbox_lr_mult = getattr(args, 'decoder_bbox_lr_mult', 1.0)
    if decoder_bbox_lr_mult != 1.0:
        param_dicts = scale_decoder_bbox_lr(model_without_ddp, param_dicts, decoder_bbox_lr_mult)
        print('Decoder/bbox LR multiplier:', decoder_bbox_lr_mult)
        print('Optimizer groups (learning rate, parameter count):',
              [(group['lr'], sum(p.numel() for p in group['params'])) for group in param_dicts])
    if args.sgd:
        optimizer = torch.optim.SGD(param_dicts, lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                      weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    if args.initialization_audit:
        from tools.owod.paired_initialization import audit_initialization
        audit_initialization(model_without_ddp, args)

    if args.dataset_file == "coco_panoptic":
        # We also evaluate AP during panoptic training, on original coco DS
        coco_val = datasets.coco.build("val", args)
        base_ds = get_coco_api_from_dataset(coco_val)
    else:
        base_ds = get_coco_api_from_dataset(dataset_val)

    resumed_test_stats = None
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = load_local_checkpoint(args.resume)
        validate_checkpoint(args, checkpoint, resume=True)
        if getattr(criterion, 'bank', None) is not None:
            if 'pseudo_bank' not in checkpoint:
                raise ValueError('G1-6 bank resume requires its saved pseudo bank')
            criterion.bank.load_state_dict(checkpoint['pseudo_bank'])
        if args.owod_manifest and not args.eval:
            missing_state = {'model', 'optimizer', 'lr_scheduler', 'epoch'} - checkpoint.keys()
            if args.owod_discovery and 'discovery_ema' not in checkpoint:
                missing_state.add('discovery_ema')
            if missing_state:
                raise ValueError('Incomplete training checkpoint: ' + ', '.join(sorted(missing_state)))
        if args.paper_baseline:
            saved_args = checkpoint.get('args')
            if (getattr(saved_args, 'paper_baseline', None) != args.paper_baseline
                    or getattr(saved_args, 'owod_stage', None) != args.owod_stage
                    or (checkpoint.get('ew_consolidated') and not args.eval)):
                raise ValueError('Resume requires an unconsolidated checkpoint from this method/stage')
            criterion.epoch = checkpoint['epoch']
        missing_keys, unexpected_keys = model_without_ddp.load_state_dict(
            checkpoint['model'], strict=bool(args.paper_baseline or args.graph_routed_adapter or args.owod_discovery))
        unexpected_keys = [k for k in unexpected_keys if not (k.endswith('total_params') or k.endswith('total_ops'))]
        if len(missing_keys) > 0:
            print('Missing Keys: {}'.format(missing_keys))
        if len(unexpected_keys) > 0:
            print('Unexpected Keys: {}'.format(unexpected_keys))
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            # Retain only the LR metadata, not a deep copy of every GPU parameter.
            p_groups = [{'lr': group['lr'], 'initial_lr': group['initial_lr']}
                        for group in optimizer.param_groups]
            optimizer.load_state_dict(checkpoint['optimizer'])
            for pg, pg_old in zip(optimizer.param_groups, p_groups):
                pg['lr'] = pg_old['lr']
                pg['initial_lr'] = pg_old['initial_lr']
            optimizer_summary = [
                {
                    'group': index,
                    'lr': group.get('lr'),
                    'initial_lr': group.get('initial_lr'),
                    'weight_decay': group.get('weight_decay'),
                    'parameter_tensors': len(group.get('params', [])),
                    'parameters': sum(parameter.numel() for parameter in group.get('params', [])),
                }
                for index, group in enumerate(optimizer.param_groups)
            ]
            print('Restored optimizer groups:', optimizer_summary)
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            if diagnostic_extension:
                from models.graph_local.instance_proposals import open_proposal_quality
                parameters = open_proposal_quality(model_without_ddp.detr.transformer.instance_proposals)
                reference = optimizer.param_groups[0]
                optimizer.add_param_group(dict(params=parameters, lr=reference['lr'],
                                               initial_lr=reference['initial_lr'], weight_decay=reference['weight_decay']))
                print('Opened proposal quality parameters:', sum(parameter.numel() for parameter in parameters),
                      'with fresh AdamW moments', flush=True)
            # todo: this is a hack for doing experiment that resume from checkpoint and also modify lr scheduler (e.g., decrease lr in advance).
            args.override_resumed_lr_drop = True
            if args.override_resumed_lr_drop:
                print('Warning: (hack) args.override_resumed_lr_drop is set to True, so args.lr_drop would override lr_drop in resumed lr_scheduler.')
                lr_scheduler.step_size = args.lr_drop
                lr_scheduler.base_lrs = list(map(lambda group: group['initial_lr'], optimizer.param_groups))
            lr_scheduler.step(lr_scheduler.last_epoch)
            args.start_epoch = checkpoint['epoch'] + 1
        # check the resumed model
        if (not args.eval and not getattr(args, 'skip_eval', False)
                and (not registered_schedule or args.start_epoch == args.epochs)):
            test_stats, coco_evaluator = evaluate(
                model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
                owod_known_class_ids=args.owod_known_class_ids,
                owod_unknown_threshold=args.unknown_threshold,
                owod_previous_class_ids=args.owod_previous_class_ids,
                owod_current_class_ids=args.owod_current_class_ids,
                owod_specification=getattr(args, "owod_evaluation", None),
                include_current_stats=report_screen_diagnostics,
                print_freq=args.eval_print_freq,
            )
            resumed_test_stats = test_stats
    
    if args.eval:
        if bbox_observer_factory is not None:
            bbox_observer = bbox_observer_factory(teacher_model)
        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors,
                                              data_loader_val, base_ds, device, args.output_dir,
                                              owod_known_class_ids=args.owod_known_class_ids,
                                              owod_unknown_threshold=args.unknown_threshold,
                                              owod_previous_class_ids=args.owod_previous_class_ids,
                                              owod_current_class_ids=args.owod_current_class_ids,
                                              owod_specification=getattr(args, "owod_evaluation", None),
                                              include_current_stats=report_screen_diagnostics,
                                              print_freq=args.eval_print_freq, bbox_observer=bbox_observer)
        if args.output_dir:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")
        stop_file_logging(file_log_state)
        return test_stats if bbox_observer is not None else None

    print("Start training")
    structured_log = None
    if args.output_dir and utils.is_main_process():
        structured_log = experiment_log_path(output_dir, "metrics.jsonl")
        prepare_log_file(structured_log, append=bool(args.resume))
        if (args.initialization_audit or args.screen_author_eval or registered_schedule) and resumed_test_stats is not None:
            from tools.owod.paired_initialization import recover_final_evaluation
            recover_final_evaluation(structured_log, args, resumed_test_stats, n_parameters,
                                     checkpoint.get('pseudo_training_stats', {}))
        completion_marker = output_dir / 'training_complete.json'
        if completion_marker.is_file():
            archive_log_file(completion_marker)
    start_time = time.time()
    discovery_teacher = None
    if args.owod_discovery:
        from models.graph_local.discovery import make_ema
        discovery_teacher = make_ema(model_without_ddp)
        if args.resume:
            resumed = load_local_checkpoint(args.resume)
            if 'discovery_ema' not in resumed:
                raise ValueError('Discovery resume requires its saved EMA teacher')
            discovery_teacher.load_state_dict(resumed['discovery_ema'], strict=True)
    end_epoch = training_epoch_limit(args)
    planned_epochs = args.epochs
    if diagnostic_extension:
        if args.start_epoch != args.epochs or end_epoch != planned_epochs:
            raise ValueError('Expected exactly one additional round after the sealed increment fit')
        planned_epochs += 1
        end_epoch = planned_epochs
    last_epoch = args.start_epoch - 1
    for epoch in range(args.start_epoch, end_epoch):
        epoch_state['value'] = epoch
        if args.paper_baseline or args.owod_discovery:
            criterion.epoch = epoch
        if args.distributed or isinstance(sampler_train, samplers.ExposureSampler):
            sampler_train.set_epoch(epoch)
        if alternate_sgd:
            print('Increment SGD exposure:', epoch, 'AB'[epoch % 2], 'steps', len(data_loader_train), flush=True)
        with RuntimeProfile(args.output_dir, device,
                steps=getattr(args, 'profile_runtime_steps', 0) if epoch == args.start_epoch else 0,
                warmup=getattr(args, 'profile_runtime_warmup', 20), epoch=epoch, rank=utils.get_rank(),
                metadata={'manifest_sha256': getattr(args, 'owod_manifest_sha256', None),
                          'stage': args.owod_stage, 'phase': args.owod_phase,
                          'batch_per_rank': args.batch_size, 'world_size': utils.get_world_size(),
                          'runtime': args.training_runtime}) as runtime_profile:
            train_stats = train_one_epoch(
                model, criterion, data_loader_train, optimizer, device, epoch, args.clip_max_norm,
                print_freq=args.print_freq, teacher=teacher_model,
                distill_old_class_ids=args.distill_old_class_ids,
                distill_class_coef=args.distill_class_coef,
                distill_bbox_coef=args.distill_bbox_coef,
                distill_score_threshold=args.distill_score_threshold,
                distill_max_queries=args.distill_max_queries,
                distill_annotated_known_ids=(args.owod_known_class_ids
                                            if getattr(args, 'screen_annotated_distill', False) else None),
                teacher_completion=args.teacher_completion,
                teacher_old_class_ids=args.teacher_old_class_ids,
                teacher_score_threshold=args.teacher_score_threshold,
                teacher_duplicate_iou=args.teacher_duplicate_iou,
                teacher_ground_truth_iou=args.teacher_ground_truth_iou,
                teacher_max_per_image=args.teacher_max_per_image,
                graph_local_class_ids=args.graph_local_class_ids,
                local_margin_coef=args.local_margin_coef,
                local_margin=args.local_margin,
                off_neighborhood_basis=off_neighborhood_basis,
                off_projection_coef=args.off_projection_coef,
                discovery_teacher=discovery_teacher, runtime_profile=runtime_profile)
        if getattr(args, 'screen_shortlist_localization', False):
            for key in ('shortlist_localization_eligible_unscaled', 'shortlist_localization_supported_unscaled',
                        'loss_shortlist_localization'):
                value = train_stats.get(key, 0)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f'Inactive or invalid shortlist localization: {key}')
        if getattr(criterion, 'within_class_rank', False) and epoch >= criterion.warmup:
            for key in ('within_class_unknown_pairs_unscaled', 'within_class_known_pairs_unscaled',
                        'loss_within_class_rank'):
                if not train_stats.get(key, 0) > 0:
                    raise ValueError(f'Inactive within-class ranking after warmup: {key}')
        lr_scheduler.step()
        if report_screen_diagnostics and device.type == 'cuda':
            train_stats['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
        if args.output_dir:
            recovery_fields = []
            if args.discovery_pseudo_epoch_offset or report_screen_diagnostics:
                recovery_fields.extend(('discovery_pseudo_scale', 'discovery_pseudo_per_image'))
            if report_screen_diagnostics:
                recovery_fields.extend(('discovery_alignment_count', 'peak_allocated_mib'))
            recovery_stats = {key: train_stats[key] for key in recovery_fields if key in train_stats}
            checkpoint_paths = [output_dir / 'checkpoint.pth']
            # Keep every epoch of a bounded supervised control for input-response
            # diagnosis, without changing its registered optimizer schedule.
            bounded_control = (end_epoch < args.epochs
                               and getattr(args, 'control_postprocess_version', None)
                               and not args.with_tree)
            # extra checkpoint before LR drop, every 5 epochs, and at a pause
            if ((epoch + 1) % args.lr_drop == 0 or (epoch + 1) % 5 == 0
                    or bounded_control
                    or epoch + 1 == end_epoch < args.epochs):
                checkpoint_paths.append(output_dir / f'checkpoint{epoch:04}.pth')
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                    **({'pseudo_training_stats': recovery_stats} if recovery_stats else {}),
                    **({'discovery_ema': discovery_teacher.state_dict()} if discovery_teacher is not None else {}),
                    **({'pseudo_bank': criterion.bank.state_dict()} if getattr(criterion, 'bank', None) is not None else {}),
                }, checkpoint_path)
            if utils.is_main_process():
                print(f'Checkpoint saved: epoch={epoch} completed_epochs={epoch + 1} '
                      f'path={checkpoint_paths[0]}', flush=True)

        should_evaluate = (not getattr(args, 'skip_eval', False) and
                            ((epoch + 1) % max(1, args.eval_interval) == 0
                             or epoch + 1 == end_epoch))
        if should_evaluate:
            test_stats, coco_evaluator = evaluate(
                model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
                owod_known_class_ids=args.owod_known_class_ids,
                owod_unknown_threshold=args.unknown_threshold,
                owod_previous_class_ids=args.owod_previous_class_ids,
                owod_current_class_ids=args.owod_current_class_ids,
                owod_specification=getattr(args, "owod_evaluation", None),
                include_current_stats=report_screen_diagnostics,
                print_freq=args.eval_print_freq,
            )
        else:
            test_stats, coco_evaluator = {}, None

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch,
                     'n_parameters': n_parameters}

        if args.output_dir and utils.is_main_process():
            with structured_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

            # for evaluation logs
            if coco_evaluator is not None:
                (output_dir / 'eval').mkdir(exist_ok=True)
                if "bbox" in coco_evaluator.coco_eval:
                    filenames = ['latest.pth']
                    if epoch % 50 == 0:
                        filenames.append(f'{epoch:03}.pth')
                    for name in filenames:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                   output_dir / "eval" / name)
        last_epoch = epoch

    if args.paper_baseline == 'ew-detr':
        beta = model_without_ddp.consolidate(args.ew_current_samples, args.ew_previous_samples)
        # Every rank evaluates the same consolidated adapter used by the next task.
        test_stats, _ = evaluate(
            model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
            owod_known_class_ids=args.owod_known_class_ids,
            owod_unknown_threshold=args.unknown_threshold,
            owod_previous_class_ids=args.owod_previous_class_ids,
            owod_current_class_ids=args.owod_current_class_ids,
            owod_specification=getattr(args, "owod_evaluation", None),
            print_freq=args.eval_print_freq)
        utils.save_on_master({'model': model_without_ddp.state_dict(), 'args': args,
                              'epoch': args.epochs - 1, 'ew_consolidated': True,
                              'merge_beta': beta}, output_dir / 'checkpoint_consolidated.pth')
        if utils.is_main_process():
            with (output_dir / 'consolidated_metrics.json').open('w') as handle:
                json.dump({'epoch': args.epochs - 1, 'merge_beta': beta,
                           **{f'test_{key}': value for key, value in test_stats.items()}}, handle)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    if args.output_dir and utils.is_main_process():
        if args.neighbor_scoped_lora:
            merged_count = merge_decoder_lora(
                model_without_ddp, last_n=args.lora_last_decoder_layers)
            utils.save_on_master({
                'model': model_without_ddp.state_dict(),
                'epoch': args.epochs - 1,
                'args': args,
                'merged_lora_linears': merged_count,
                'source_checkpoint': str(output_dir / 'checkpoint.pth'),
            }, output_dir / 'checkpoint_merged.pth')
            print('Merged {} LoRA linears into checkpoint_merged.pth'.format(merged_count))
        write_training_status(output_dir, planned_epochs, last_epoch, total_time,
                              'checkpoint_merged.pth' if args.neighbor_scoped_lora else None)
    if last_epoch + 1 < args.epochs:
        print(f'Training paused: completed_epochs={last_epoch + 1}/{args.epochs}; '
              'checkpoint retained; stage is incomplete. Resume the unchanged plan to continue.', flush=True)
    for handle in classifier_hook_handles:
        handle.remove()
    stop_file_logging(file_log_state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Deformable DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
