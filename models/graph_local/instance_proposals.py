"""Category-independent geometry and mixed decoder references for instance discovery."""

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import nms

from util.box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from util.training_runtime import scale_gradient


SMALL_BOX_EXTENT_WEIGHT = 0.1
SMALL_BOX_QUALITY_WEIGHT = 0.1
COVERAGE_RANK_WEIGHT = 0.1
COVERAGE_RANK_MARGIN = 0.1
LEVEL_ALIGNMENT_WEIGHT = 0.1
LEVEL_ALIGNMENT_IOU = 0.5
SHORTLIST_LOCALIZATION_WEIGHT = 1.


def encoder_shortlist(valid_ids, scores, capacity):
    return valid_ids[scores[valid_ids].topk(min(len(valid_ids), capacity)).indices]


def select_encoder_cells(boxes, valid_ids, scores, quota, shortlist_multiplier=12):
    pool = encoder_shortlist(valid_ids, scores, quota * shortlist_multiplier)
    keep = nms(box_cxcywh_to_xyxy(boxes[pool]).float(), scores[pool].float(), 0.6)[:quota]
    return pool[keep]


class InstanceProposals(nn.Module):
    shortlist_multiplier = 12

    def __init__(self, dim, *, rank_feature_grad_scale=1., isolate_size_balance=False):
        super().__init__()
        if isolate_size_balance and rank_feature_grad_scale != 0.:
            raise ValueError('Head-only size correction requires the detached quality scores')
        self.isolate_size_balance = isolate_size_balance
        self.rank_feature_grad_scale = rank_feature_grad_scale
        self.rank_within_level = False
        self.match_encoder_counts = False
        self.finest_anchor_size = 0.05
        self.offset = nn.Linear(dim, 4)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.quality = nn.Sequential(nn.Linear(dim + 4, 32), nn.ReLU(), nn.Linear(32, 1))
        self.position = nn.Linear(4, dim)

    def within_level_scores(self, quality, masks, row):
        # Compare valid cells by within-level rank; ties use the original quality.
        rank = torch.full_like(quality, len(quality), dtype=torch.long)
        offset = 0
        for mask in masks:
            ids = torch.where(~mask[row].flatten())[0] + offset
            order = ids[torch.argsort(quality[ids], descending=True, stable=True)]
            rank[order] = torch.arange(len(order), device=quality.device)
            offset += mask[row].numel()
        by_quality = torch.argsort(quality, descending=True, stable=True)
        ordered = by_quality[torch.argsort(rank[by_quality], stable=True)]
        priority = torch.empty_like(quality, dtype=torch.float32)
        priority[ordered] = torch.arange(len(ordered), 0, -1, device=quality.device, dtype=priority.dtype)
        return priority

    def logits(self, features, boxes):
        return self.quality(torch.cat((features, boxes.detach()), -1)).squeeze(-1)

    def finest_anchor_sides(self, features, mask, xy):
        return torch.full_like(xy, self.finest_anchor_size)

    def forward(self, memory, masks, query, content, references):
        anchors = []
        for level, mask in enumerate(masks):
            height, width = mask.shape[-2:]
            y, x = torch.meshgrid(
                torch.arange(height, device=mask.device),
                torch.arange(width, device=mask.device),
                indexing="ij",
            )
            valid_wh = torch.stack(((~mask[:, 0]).sum(-1), (~mask[:, :, 0]).sum(-1)), -1)
            xy = (torch.stack((x, y), -1).flatten(0, 1) + 0.5) / valid_wh[:, None].clamp_min(1)
            if level == 0:
                sides = self.finest_anchor_sides(memory[:, :height * width], mask, xy)
            else:
                sides = torch.full_like(xy, min(0.8, 0.05 * 2**level))
            anchors.append(torch.cat((xy, sides), -1))
        anchors = torch.cat(anchors, 1)
        valid = ~torch.cat([mask.flatten(1) for mask in masks], 1)
        anchor_logits = torch.logit(anchors.clamp(0.001, 0.999))
        boxes = (anchor_logits + self.offset(memory)).sigmoid()
        logits = self.logits(memory, boxes)
        from .instance_transfer import SETTINGS

        quota = max(1, int(query.size(1) * SETTINGS["proposal_fraction"]))
        indices, live, natural_counts = [], [], []
        for row in range(len(boxes)):
            with torch.no_grad():
                ids = torch.where(valid[row])[0]
                quality = logits[row]
                if self.match_encoder_counts:
                    global_ids = select_encoder_cells(boxes[row], ids, quality, quota, self.shortlist_multiplier)
                    priority = self.within_level_scores(quality, masks, row)
                    level_ids = select_encoder_cells(boxes[row], ids, priority, quota, self.shortlist_multiplier)
                    counts = (len(global_ids), len(level_ids))
                    natural_counts.append(counts)
                    chosen = (level_ids if self.rank_within_level else global_ids)[:min(counts)]
                else:
                    priority = self.within_level_scores(quality, masks, row) if self.rank_within_level else quality
                    chosen = select_encoder_cells(boxes[row], ids, priority, quota, self.shortlist_multiplier)
                indices.append(F.pad(chosen, (0, quota - len(chosen))))
                live.append(torch.arange(quota, device=memory.device) < len(chosen))
        index = torch.stack(indices)
        active = torch.stack(live)[..., None]
        rows = torch.arange(len(index), device=memory.device)[:, None]
        selected = boxes[rows, index].detach()

        def mix(original, replacement):
            return torch.cat(
                (torch.where(active, replacement, original[:, :quota]), original[:, quota:]), 1
            )

        state = dict(
            boxes=boxes,
            logits=logits,
            anchors=anchors,
            valid=valid,
            memory=memory,
            masks=masks,
            chosen=index,
            active=active.squeeze(-1),
        )
        if self.training and self.rank_feature_grad_scale != 1.:
            rank_features = (memory.detach() if self.rank_feature_grad_scale == 0.
                             else scale_gradient(memory, self.rank_feature_grad_scale))
            state["rank_logits"] = self.logits(rank_features, boxes)
            if self.isolate_size_balance:
                state["head_only_boxes"] = (anchor_logits + self.offset(memory.detach())).sigmoid()
        if self.match_encoder_counts:
            state["natural_counts"] = natural_counts
        return (
            mix(query, self.position(selected)),
            mix(content, memory[rows, index]),
            mix(references, selected[..., :2]),
            state,
        )

    def refined_features(self, state, boxes):
        # Sample the encoder level whose nominal object scale best fits the refined box.
        masks = state["masks"]
        scale = boxes[..., 2:].detach().prod(-1).clamp_min(1e-8).sqrt()
        level_ids = (scale / 0.05).log2().round().long().clamp(0, len(masks) - 1)
        maps = state["memory"].split([m.shape[1] * m.shape[2] for m in masks], dim=1)
        features = []
        for mask, feature in zip(masks, maps):
            b, h, w = mask.shape
            valid = torch.stack(((~mask[:, 0]).sum(-1) / w, (~mask[:, :, 0]).sum(-1) / h), -1)
            grid = (2 * boxes[..., :2].detach() * valid[:, None] - 1).unsqueeze(2)
            sample = F.grid_sample(
                feature.transpose(1, 2).reshape(b, -1, h, w),
                grid,
                align_corners=False,
                padding_mode="border",
            )
            features.append(sample.squeeze(-1).transpose(1, 2))
        stacked = torch.stack(features, dim=2)
        row = torch.arange(len(boxes), device=boxes.device)[:, None]
        q = torch.arange(boxes.shape[1], device=boxes.device)
        return stacked[row, q, level_ids]

    def refined_quality(self, state, boxes):
        return self.logits(self.refined_features(state, boxes), boxes)


def anchor_distance(gt, anchors):
    scale = gt[..., 2:].clamp_min(0.01)
    center = ((gt[..., :2] - anchors[..., :2]) / scale).abs().sum(-1)
    extent = (scale.log() - anchors[..., 2:].log()).abs().sum(-1)
    return center + 0.5 * extent


def nearby_anchor_ids(gt, anchors, valid_ids):
    """Select the anchor cells used for each released target's geometry supervision."""
    distance = anchor_distance(gt[:, None], anchors[None])
    return valid_ids[distance[:, valid_ids].topk(min(16, len(valid_ids)), largest=False).indices]


def open_proposal_quality(selector):
    """Open only the native quality MLP after restoring the frozen Task 2 policy."""
    parameters = list(selector.quality.parameters())
    if any(parameter.requires_grad for parameter in parameters):
        raise ValueError('The diagnostic parent must have frozen proposal quality parameters')
    selector.quality.requires_grad_(True)
    return parameters


def small_box_extent_loss(gt, source_area, anchors, near, pred):
    small = torch.where(source_area < 32**2)[0]
    cells = near[small, :4]
    target_ids = small[:, None].expand_as(cells).flatten()
    cells = cells.flatten()
    # A shared cell gets one size target. Stable ties use the earlier annotation.
    distance_order = torch.argsort(anchor_distance(gt[target_ids], anchors[cells]), stable=True)
    cell_order = distance_order[torch.argsort(cells[distance_order], stable=True)]
    sorted_cells = cells[cell_order]
    first = torch.ones_like(sorted_cells, dtype=torch.bool)
    first[1:] = sorted_cells[1:] != sorted_cells[:-1]
    keep = cell_order[first]
    expected = gt[target_ids[keep], 2:].float().clamp_min(1e-6)
    observed = pred[small, :4, 2:].reshape(-1, 2)[keep].float().clamp_min(1e-6)
    return F.smooth_l1_loss(observed.log(), expected.log(), reduction="sum")


def coverage_rank_loss(state, targets):
    """Lift one accurate dense cell per released medium object above the native shortlist cutoff."""
    rank_logits = state['rank_logits']  # same scorer, detached features and geometry
    loss = rank_logits.sum() * 0
    eligible = 0
    active = rank_logits.new_zeros(())
    capacity = state['chosen'].shape[1] * InstanceProposals.shortlist_multiplier
    for row, target in enumerate(targets):
        with torch.no_grad():
            area = target['source_box_area']
            medium = target['source_ordinary'] & (area >= 32**2) & (area < 96**2)
            gt = target['boxes'][medium]
            if not len(gt):
                continue
            cells = torch.where(state['valid'][row])[0]
            if len(cells) <= capacity:
                continue
            boxes = state['boxes'][row, cells]
            iou, _ = box_iou(box_cxcywh_to_xyxy(gt.float()), box_cxcywh_to_xyxy(boxes.float()))
            accurate = iou > .5
            scores = state['logits'][row, cells]
            cutoff = scores.topk(capacity).values[-1]
            # Choose by native quality among hits so an already covered GT needs no second cell.
            best = scores.expand_as(iou).masked_fill(~accurate, -torch.inf).argmax(1)
            winners = cells[best[accurate.any(1)]]
        gaps = (cutoff + COVERAGE_RANK_MARGIN - rank_logits[row, winners]).relu()
        loss = loss + gaps.sum()
        eligible += len(winners)
        active += (gaps.detach() > 0).sum()
    return dict(loss_coverage_rank=loss / max(1, eligible),
                coverage_rank_targets=rank_logits.new_tensor(eligible),
                coverage_rank_active=active)


@torch.no_grad()
def level_representatives(state, row, target):
    """Select one accurate cell and one local rival per object and feature level."""
    gt = box_cxcywh_to_xyxy(target['boxes'].float())
    boxes = state['boxes'][row].float()
    overlap, _ = box_iou(gt, box_cxcywh_to_xyxy(boxes))
    # Assign before filtering sizes so another released object's best cell
    # cannot become a negative here. Padded cells never enter the lists.
    owner = overlap.argmax(0)
    ids = torch.where(target['source_ordinary'] & (target['source_box_area'] < 96**2))[0]
    eligible = (owner[None] == ids[:, None]) & state['valid'][row][None]
    overlap = overlap[ids]
    center = boxes[None, :, :2]
    inside = ((center >= gt[ids, None, :2]) & (center <= gt[ids, None, 2:])).all(-1)
    positive = eligible & (overlap > LEVEL_ALIGNMENT_IOU)
    rival = eligible & inside & (overlap > 0) & (overlap <= LEVEL_ALIGNMENT_IOU)
    quality = state['logits'][row].expand_as(overlap)
    values = torch.stack((overlap.masked_fill(~positive, -torch.inf),
                          quality.masked_fill(~rival, -torch.inf)))
    indices, present = [], []
    offset = 0
    for mask in state['masks']:
        end = offset + mask[row].numel()
        best, index = values[:, :, offset:end].max(-1)
        indices.append(index + offset)
        present.append(best > -torch.inf)
        offset = end
    return torch.stack(indices, -1), torch.stack(present, -1)


def level_alignment_loss(state, targets):
    """Maximize the share of native quality mass assigned to well-localized cells."""
    logits = state['rank_logits']
    loss = logits.sum() * 0
    supported = logits.new_zeros(())
    active = logits.new_zeros(())
    for row, target in enumerate(targets):
        if not len(target['boxes']):
            continue
        indices, present = level_representatives(state, row, target)
        has_positive, has_rival = present.any(-1)
        supported += has_positive.sum()
        use = has_positive & has_rival
        active += use.sum()
        # Limit the gradient to the existing detached-feature quality scorer.
        scores = logits[row, indices[:, use]].float().masked_fill(~present[:, use], -torch.inf)
        log_all = scores.transpose(0, 1).flatten(1).logsumexp(1)
        log_positive = scores[0].logsumexp(1)
        loss = loss + (log_all - log_positive).sum()
    return dict(loss_level_alignment=loss / active.clamp_min(1),
                level_alignment_supported=supported, level_alignment_active=active)


def shortlist_localization_loss(state, targets):
    """Regress one overlapping pre-NMS proposal for missed, dense-covered released objects."""
    boxes = state['head_only_boxes']
    loss = boxes.sum() * 0
    eligible = boxes.new_zeros(())
    supported = boxes.new_zeros(())
    total = 0
    capacity = state['chosen'].shape[1] * InstanceProposals.shortlist_multiplier
    for row, target in enumerate(targets):
        gt = box_cxcywh_to_xyxy(target['boxes'].float())
        total += len(gt)
        if not len(gt):
            continue
        with torch.no_grad():
            valid = torch.where(state['valid'][row])[0]
            if len(valid) <= capacity:
                continue
            pool = encoder_shortlist(valid, state['logits'][row], capacity)
            overlap, _ = box_iou(gt, box_cxcywh_to_xyxy(state['boxes'][row].float()))
            shortlist = overlap[:, pool]
            missed = (target['source_ordinary'] & (target['source_box_area'] < 96**2)
                      & (overlap[:, valid].amax(1) >= .5) & (shortlist.amax(1) < .5))
            eligible += missed.sum()
            # All released objects compete for ownership, including large ones.
            owner = shortlist.argmax(0)
            owned = owner[None] == torch.arange(len(gt), device=gt.device)[:, None]
            best, position = shortlist.masked_fill(~owned, 0.).max(1)
            use = missed & (best > 0)
            cells = pool[position[use]]
            supported += use.sum()
        if len(cells):
            # Only the existing offset head receives the extra gradient.
            pred = box_cxcywh_to_xyxy(boxes[row, cells].float())
            loss = loss + (1. - generalized_box_iou(pred, gt[use]).diagonal()).sum()
    return dict(loss_shortlist_localization=loss / max(1, total),
                shortlist_localization_eligible=eligible, shortlist_localization_supported=supported)


def geometry_losses(state, targets, *, supervise_extent=False, supervise_quality=False, category_weights=None,
                    current_rank_classes=None, size_weights=None):
    # Only released boxes supervise geometry. Sample close and offset anchors for quality.
    loss = state["boxes"].sum() * 0 + state["logits"].sum() * 0
    extent_loss = state["boxes"].new_zeros(())
    rank_current = current_rank_classes is not None
    quality_loss = state["logits"].sum() * 0 if supervise_quality or rank_current else None
    ranked_targets = 0
    count = 0
    for row, target in enumerate(targets):
        gt = target["boxes"]
        if not len(gt):
            continue
        anchors = state["anchors"][row]
        valid_ids = torch.where(state["valid"][row])[0]
        near = nearby_anchor_ids(gt, anchors, valid_ids)
        pred = state["boxes"][row, near]
        a = box_cxcywh_to_xyxy(pred.detach())
        b = box_cxcywh_to_xyxy(gt[:, None])
        inter = (
            (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
            .clamp_min(0)
            .prod(-1)
        )
        iou = inter / (pred.detach()[..., 2:].prod(-1) + gt[:, None, 2:].prod(-1) - inter).clamp_min(1e-8)
        quality = F.binary_cross_entropy_with_logits(state["logits"][row, near], iou, reduction="none").mean(-1)
        if size_weights is None and category_weights is None:
            loss = loss + F.l1_loss(pred[:, :1], gt[:, None], reduction="sum") + quality.sum()
        else:
            if size_weights is not None:
                # Use pre-augmentation area, retaining the original GT count denominator.
                area = target['source_box_area']
                bucket = (area >= 32**2).long() + (area >= 96**2).long()
                weights = torch.where(target['source_ordinary'], size_weights[bucket].to(quality),
                                      torch.ones_like(quality))
            else:
                weights = category_weights[target["labels"]].to(quality)
            regression = F.l1_loss(pred[:, 0], gt, reduction="none").sum(-1)
            if "head_only_boxes" in state:
                # L + (w - 1) L(stopgrad(memory)) preserves the weighted gradients
                # at both proposal heads and the ordinary gradient at encoder memory.
                head_pred = state["head_only_boxes"][row, near[:, 0]]
                head_reg = F.l1_loss(head_pred, gt, reduction="none").sum(-1)
                head_quality = F.binary_cross_entropy_with_logits(
                    state["rank_logits"][row, near], iou, reduction="none").mean(-1)
                loss = loss + regression.sum() + quality.sum() + ((weights - 1) * (head_reg + head_quality)).sum()
            else:
                loss = loss + (weights * regression).sum() + (weights * quality).sum()
        if supervise_extent:
            extent_loss = extent_loss + small_box_extent_loss(gt, target["source_box_area"], anchors, near, pred)
        if supervise_quality or rank_current:
            if rank_current:
                labels = target['labels']
                scope = (torch.isin(labels, labels.new_tensor(current_rank_classes)) & target['source_ordinary']
                         & (target['source_box_area'] >= 32**2))
            else:
                scope = target['source_box_area'] < 32**2
            accurate = (iou > .5) & scope[:, None]
            eligible = accurate.any(dim=1)
            if eligible.any():
                quality = state.get("rank_logits", state["logits"])[row]
                candidate_scores = quality[near[eligible]].masked_fill(~accurate[eligible], -torch.inf)
                best = candidate_scores.amax(dim=1)
                shortlist_size = state["chosen"].shape[1] * InstanceProposals.shortlist_multiplier
                cutoff = quality.detach()[valid_ids].topk(min(len(valid_ids), shortlist_size)).values[-1]
                quality_loss = quality_loss + (cutoff + .1 - best).relu().sum()
                ranked_targets += len(best)
        count += len(gt)
    losses = {"loss_geometry": loss / max(count, 1)}
    if supervise_extent:
        losses["loss_small_box_extent"] = extent_loss / max(count, 1)
    if supervise_quality:
        losses["loss_small_box_quality_rank"] = quality_loss / max(ranked_targets, 1)
    if rank_current:
        losses['loss_current_positive_rank'] = quality_loss / max(ranked_targets, 1)
        losses['current_positive_rank_targets'] = state['logits'].new_tensor(ranked_targets)
    return losses
