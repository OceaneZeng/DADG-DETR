# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
Deformable DETR model and criterion classes.
"""
import torch
import torch.nn.functional as F
from torch import nn
import math

from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .backbone import build_backbone
from .matcher import build_matcher
from .segmentation import (DETRsegm, PostProcessPanoptic, PostProcessSegm,
                           dice_loss, sigmoid_focal_loss)
from .deformable_transformer import build_deforamble_transformer
from .owod_detector import unknown_score
import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class DeformableDETR(nn.Module):
    """ This is the Deformable DETR module that performs object detection """
    def __init__(self, backbone, transformer, num_classes, num_queries, num_feature_levels,
                 aux_loss=True, with_box_refine=False, two_stage=False):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            with_box_refine: iterative bounding box refinement
            two_stage: two-stage Deformable DETR
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.num_feature_levels = num_feature_levels
        if not two_stage:
            self.query_embed = nn.Embedding(num_queries, hidden_dim*2)
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.two_stage = two_stage
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = (transformer.decoder.num_layers + 1) if two_stage else transformer.decoder.num_layers
        if with_box_refine:
            self.class_embed = _get_clones(self.class_embed, num_pred)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
            self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            self.transformer.decoder.bbox_embed = None
        if two_stage:
            # hack implementation for two-stage
            self.transformer.decoder.class_embed = self.class_embed
            for box_embed in self.bbox_embed:
                nn.init.constant_(box_embed.layers[-1].bias.data[2:], 0.0)

    def forward(self, samples: NestedTensor, *, final_only=False):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x (num_classes + 1)]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, height, width). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        query_embeds = None
        if not self.two_stage:
            query_embeds = self.query_embed.weight
        cascade_decoder = getattr(self, 'cascade_decoder', False)
        decoded = self.transformer(srcs, masks, pos, query_embeds,
                                   cascade_decoder=cascade_decoder)
        if cascade_decoder:
            (class_hs, init_reference, _class_references, enc_outputs_class,
             enc_outputs_coord_unact, hs, inter_references) = decoded
        else:
            hs, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact = decoded
            class_hs = hs

        outputs_classes = []
        outputs_coords = []
        # Teacher consumers need only the final predictions. Decoder-internal
        # refinement still runs in the transformer; skip only unused heads here.
        levels = [hs.shape[0] - 1] if final_only else range(hs.shape[0])
        for lvl in levels:
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            outputs_class = self.class_embed[lvl](hs[lvl])
            tmp = self.bbox_embed[lvl](hs[lvl])
            if reference.shape[-1] == 4:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            outputs_coord = tmp.sigmoid()
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
        outputs_class = torch.stack(outputs_classes)
        outputs_coord = torch.stack(outputs_coords)

        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
        if hasattr(self.transformer, 'instance_proposals'):
            out['geometry'] = enc_outputs_class
            out['geometry_quality'] = self.transformer.instance_proposals.refined_quality(
                enc_outputs_class, out['pred_boxes']).sigmoid()
        from .graph_local.routed_adapter import routing_outputs
        routes = routing_outputs(self)
        if routes:
            out['adapter_routes'] = routes
        if self.aux_loss and not final_only:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)

        if self.two_stage:
            enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
            out['enc_outputs'] = {'pred_logits': enc_outputs_class, 'pred_boxes': enc_outputs_coord}
        if getattr(self, 'return_baseline_features', False):
            out['decoder_features'] = class_hs
            if cascade_decoder:
                out['location_decoder_features'] = hs
            out['attention_feature'] = features[1].tensors
            out['padded_size'] = samples.tensors.shape[-2:]
        return out

    @torch.no_grad()
    def forward_teacher(self, samples, *, purpose='distillation'):
        if self.training:
            raise ValueError('Teacher forward requires eval mode')
        if purpose != 'distillation':
            raise ValueError('Plain detector supports only distillation teacher outputs')
        outputs = self(samples, final_only=True)
        return {key: outputs[key] for key in ('pred_logits', 'pred_boxes')}

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]


PREVIOUS_HARD_NEGATIVE_TOPK = 50
PREVIOUS_HARD_NEGATIVE_MAX_IOU = 0.5


class SetCriterion(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, losses, focal_alpha=0.25):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.active_class_ids = None
        self.final_known_iou_quality = False
        self.register_buffer('double_weight_box_ids', None, persistent=False)
        self.register_buffer('current_low_iou_box_ids', None, persistent=False)
        self.current_low_iou_giou_only = False
        self.register_buffer('double_positive_columns', None, persistent=False)
        self.register_buffer('previous_hard_negative_ids', None, persistent=False)
        self.register_buffer('previous_hard_negative_columns', None, persistent=False)

    def enable_previous_hard_negatives(self, previous_ids):
        columns = [self.active_class_ids.index(class_id) for class_id in previous_ids]
        self.previous_hard_negative_ids = torch.tensor(previous_ids, dtype=torch.long)
        self.previous_hard_negative_columns = torch.tensor(columns, dtype=torch.long)

    @torch.no_grad()
    def previous_hard_negative_mask(self, logits, boxes, targets, indices, query_weights):
        scores = logits[..., self.previous_hard_negative_columns].detach().flatten(1)
        hardest = scores.topk(min(PREVIOUS_HARD_NEGATIVE_TOPK, scores.shape[1]), dim=1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, hardest, True)
        selected = selected.view(logits.shape[0], logits.shape[1], -1)
        for image, (target, (matched, _)) in enumerate(zip(targets, indices)):
            iou, _ = box_ops.box_iou(box_ops.box_cxcywh_to_xyxy(boxes[image].detach()),
                                     box_ops.box_cxcywh_to_xyxy(target['boxes']))
            same_class = target['labels'][:, None] == self.previous_hard_negative_ids
            overlaps = (iou[..., None] > PREVIOUS_HARD_NEGATIVE_MAX_IOU) & same_class
            selected[image] &= ~overlaps.any(dim=1)
            selected[image, matched] = False
        if query_weights is not None:
            selected &= query_weights[..., None] > 0
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[..., self.previous_hard_negative_columns] = selected
        return mask

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True, final_decoder=False):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:,:,:-1]
        supervised_logits = src_logits
        if self.active_class_ids is not None:
            supervised_logits = src_logits[..., self.active_class_ids]
            target_classes_onehot = target_classes_onehot[..., self.active_class_ids]
        query_weights = outputs.get('query_label_weights')
        if query_weights is not None:
            query_weights = query_weights.clone()
            query_weights[idx] = 1  # Auxiliary matching may differ; GT is never ignored.
        positive_columns = self.double_positive_columns if self.training else None
        hard_negatives = None
        if self.training and self.previous_hard_negative_ids is not None:
            hard_negatives = self.previous_hard_negative_mask(
                supervised_logits, outputs['pred_boxes'], targets, indices, query_weights)
        positive_quality = None
        if self.training and final_decoder and self.final_known_iou_quality:
            matched, columns = target_classes_onehot[idx].nonzero(as_tuple=True)
            batch_indices, query_indices = (indices.to(matched.device) for indices in idx)
            quality_index = (batch_indices[matched], query_indices[matched], columns)
            predicted = outputs['pred_boxes'][quality_index[:2]].detach().float()
            labeled = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)])[matched].float()
            iou = box_ops.box_iou(box_ops.box_cxcywh_to_xyxy(predicted),
                                  box_ops.box_cxcywh_to_xyxy(labeled))[0].diagonal()
            positive_quality = quality_index, iou.clamp(0, 1)
        loss_ce = sigmoid_focal_loss(supervised_logits, target_classes_onehot, num_boxes,
                                    alpha=self.focal_alpha, gamma=2, query_weights=query_weights,
                                    double_positive_columns=positive_columns,
                                    double_negative_mask=hard_negatives,
                                    positive_quality=positive_quality) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}
        if positive_columns is not None:
            losses['current_positive_matches'] = target_classes_onehot[..., positive_columns].sum()
        if hard_negatives is not None:
            losses['previous_hard_negative_terms'] = hard_negatives.sum().float()

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Focal-loss Deformable DETR has no explicit no-object logit. The old
        # argmax-based calculation treated the final foreground class as
        # background and made this diagnostic almost equal to num_queries.
        card_pred = (pred_logits.sigmoid().max(-1).values > 0.5).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes, final_decoder=False):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, h, w), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        src_xyxy = box_ops.box_cxcywh_to_xyxy(src_boxes)
        target_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(src_xyxy, target_xyxy))
        if (self.training and self.current_low_iou_box_ids is not None
                and (final_decoder or not self.current_low_iou_giou_only)):
            labels = torch.cat([t['labels'][i] for t, (_, i) in zip(targets, indices)])
            matched_iou = box_ops.box_iou(src_xyxy.detach(), target_xyxy)[0].diag()
            weighted = torch.isin(labels, self.current_low_iou_box_ids) & (matched_iou <= 0.5)
            weights = 1 + weighted.to(loss_bbox.dtype)
            if not self.current_low_iou_giou_only:
                loss_bbox = loss_bbox * weights[:, None]
            loss_giou = loss_giou * weights
            losses['current_low_iou_box_matches'] = weighted.sum().to(loss_bbox.dtype)
        elif self.training and self.double_weight_box_ids is not None:
            labels = torch.cat([t['labels'][i] for t, (_, i) in zip(targets, indices)])
            old = torch.isin(labels, self.double_weight_box_ids)
            weights = 1 + old.to(loss_bbox.dtype)
            loss_bbox = loss_bbox * weights[:, None]
            loss_giou = loss_giou * weights
            losses['old_box_matches'] = old.sum().to(loss_bbox.dtype)
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"]

        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list([t["masks"] for t in targets]).decompose()
        target_masks = target_masks.to(src_masks)

        src_masks = src_masks[src_idx]
        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks[tgt_idx].flatten(1)

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs' and k != 'enc_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)
        route_loss = None
        if outputs.get('adapter_routes'):
            from .graph_local.routed_adapter import routing_loss
            route_loss = routing_loss(outputs['adapter_routes'], targets, indices)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            kwargs = {'final_decoder': True} if loss in ('labels', 'boxes') else {}
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes, **kwargs))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs['log'] = False
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if 'enc_outputs' in outputs:
            enc_outputs = outputs['enc_outputs']
            bin_targets = copy.deepcopy(targets)
            for bt in bin_targets:
                bt['labels'] = torch.zeros_like(bt['labels'])
            indices = self.matcher(enc_outputs, bin_targets)
            for loss in self.losses:
                if loss == 'masks':
                    # Intermediate masks losses are too costly to compute, we ignore them.
                    continue
                kwargs = {}
                if loss == 'labels':
                    # Logging is enabled only for the last layer
                    kwargs['log'] = False
                l_dict = self.get_loss(loss, enc_outputs, bin_targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_enc': v for k, v in l_dict.items()}
                losses.update(l_dict)

        if route_loss is not None:
            losses['loss_adapter_route'] = route_loss
            losses['adapter_active_fraction'] = torch.stack([
                (logits.detach().argmax(-1) != len(ids)).float().mean()
                for logits, ids in outputs['adapter_routes']]).mean()
        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""

    def __init__(self, unknown_threshold=0.5, known_ids=None, max_detections=100, include_unknown=True):
        super().__init__()
        self.unknown_threshold = float(unknown_threshold)
        self.known_ids = known_ids
        self.max_detections = max_detections
        self.include_unknown = include_unknown

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        if self.known_ids is not None:
            categories = torch.tensor(self.known_ids, device=out_logits.device)
            prob = prob[..., categories]
            unknown = 1. - prob.amax(-1) if self.include_unknown else torch.zeros_like(prob[..., 0])
            if self.include_unknown and len(self.known_ids) < 80:
                categories = torch.cat([categories, categories.new_tensor([91])])
                prob = torch.cat([prob, unknown[..., None]], -1)
        else:
            categories = torch.arange(out_logits.shape[-1], device=out_logits.device)
            unknown = unknown_score(outputs)
        topk_values, topk_indexes = torch.topk(prob.flatten(1),
                                             min(self.max_detections, prob[0].numel()), dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // len(categories)
        labels = categories[topk_indexes % len(categories)]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        topk_unknown = torch.gather(unknown, 1, topk_boxes)
        results = []
        for s, l, b, u in zip(scores, labels, boxes, topk_unknown):
            results.append({
                'scores': s,
                'labels': l,
                'boxes': b,
                'unknown_scores': u,
                'unknown_mask': u >= self.unknown_threshold,
            })

        return results


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build(args):
    requested_num_classes = getattr(args, 'num_classes', None)
    num_classes = requested_num_classes if requested_num_classes is not None \
        else (20 if args.dataset_file != 'coco' else 91)
    if args.dataset_file == "coco_panoptic" and requested_num_classes is None:
        num_classes = 250
    device = torch.device(args.device)

    backbone = build_backbone(args)

    transformer = build_deforamble_transformer(args)
    model = DeformableDETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        num_feature_levels=args.num_feature_levels,
        aux_loss=args.aux_loss,
        with_box_refine=args.with_box_refine,
        two_stage=args.two_stage,
    )
    if args.masks:
        model = DETRsegm(model, freeze_detr=(args.frozen_weights is not None))
    matcher = build_matcher(args)
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    if args.masks:
        weight_dict["loss_mask"] = args.mask_loss_coef
        weight_dict["loss_dice"] = args.dice_loss_coef
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        aux_weight_dict.update({k + f'_enc': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    losses = ['labels', 'boxes', 'cardinality']
    if args.masks:
        losses += ["masks"]
    # num_classes, matcher, weight_dict, losses, focal_alpha=0.25
    criterion = SetCriterion(num_classes, matcher, weight_dict, losses,
                             focal_alpha=args.focal_alpha)
    criterion.active_class_ids = getattr(args, 'owod_known_class_ids', None)
    if getattr(args, 'screen_double_old_box_loss', False):
        criterion.double_weight_box_ids = torch.tensor(args.owod_previous_class_ids, dtype=torch.long)
    if getattr(args, 'screen_double_current_low_iou_boxes', False):
        criterion.current_low_iou_box_ids = torch.tensor(args.owod_current_class_ids, dtype=torch.long)
    if getattr(args, 'owod_fit_double_increment_current_giou', False):
        criterion.current_low_iou_box_ids = torch.tensor(args.owod_current_class_ids, dtype=torch.long)
        criterion.current_low_iou_giou_only = True
    if getattr(args, 'screen_double_previous_hard_negatives', False):
        criterion.enable_previous_hard_negatives(args.owod_previous_class_ids)
    positive_ids = getattr(args, 'screen_tail_positive_ids', None)
    if getattr(args, 'screen_double_current_positives', False) or getattr(args, 'owod_fit_double_current_positives', False):
        positive_ids = args.owod_current_class_ids
    if positive_ids:
        criterion.double_positive_columns = torch.isin(torch.tensor(criterion.active_class_ids),
                                                      torch.tensor(positive_ids))
    criterion.to(device)
    postprocessors = {'bbox': PostProcess(
        unknown_threshold=getattr(args, 'unknown_threshold', 0.5),
        known_ids=getattr(args, 'owod_known_class_ids', None),
        max_detections=getattr(args, 'owod_max_detections', 100),
        # A supervised control has no learned foreground/unknown head. Low
        # known confidence is usually background, not evidence of an object.
        include_unknown=bool(getattr(args, 'paper_baseline', '') or
                             getattr(args, 'graph_routed_adapter', False)))}
    if args.masks:
        postprocessors['segm'] = PostProcessSegm()
        if args.dataset_file == "coco_panoptic":
            is_thing_map = {i: i <= 90 for i in range(201)}
            postprocessors["panoptic"] = PostProcessPanoptic(is_thing_map, threshold=0.85)

    return model, criterion, postprocessors
