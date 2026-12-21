from types import SimpleNamespace

import pytest
import torch

from models.deformable_detr import SetCriterion
from models.graph_local.discovery import DiscoveryCriterion
from models.graph_local.discovery_candidates import mine_candidates
from models.graph_local.tests.test_discovery import args, evidence
from models.matcher import HungarianMatcher
from util.box_ops import box_cxcywh_to_xyxy


def test_exclude_boxes_suppresses_overlapping_pseudo_and_background():
    outputs, targets = evidence()
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    baseline = mine_candidates(outputs, targets, indices, [1], outputs['discovery_teacher'])
    assert baseline['pseudo'][0, 1].item() is True
    assert baseline['background'][0, 2].item() is True

    # Empty exclusion tensor keeps baseline bit-identical
    empty = [torch.zeros((0, 4), dtype=outputs['pred_boxes'].dtype)]
    same = mine_candidates(outputs, targets, indices, [1], outputs['discovery_teacher'],
                           exclude_boxes=empty, exclude_iou=.3)
    assert torch.equal(same['pseudo'], baseline['pseudo'])
    assert torch.equal(same['background'], baseline['background'])

    # Exclude query 1 (pseudo) using an overlapping teacher old-class box
    q1_xyxy = box_cxcywh_to_xyxy(outputs['pred_boxes'][0, 1:2].detach())
    filtered = mine_candidates(outputs, targets, indices, [1], outputs['discovery_teacher'],
                               exclude_boxes=[q1_xyxy], exclude_iou=.3)
    assert filtered['pseudo'][0, 1].item() is False
    assert filtered['background'][0, 1].item() is False
    assert filtered['background'][0, 2].item() is True


def test_exclude_boxes_in_discovery_criterion_and_validation():
    outputs, targets = evidence()
    cfg = args()
    cfg.discovery_filter_teacher_old_pseudo = True
    cfg.discovery_filter_teacher_old_score = .3
    cfg.discovery_filter_teacher_old_iou = .3
    base = SetCriterion(7, HungarianMatcher(), {}, ['labels'])
    criterion = DiscoveryCriterion(base, None, cfg)
    q1_xyxy = box_cxcywh_to_xyxy(outputs['pred_boxes'][0, 1:2].detach())
    outputs['discovery_old_teacher_boxes'] = [q1_xyxy]
    losses = criterion(outputs, targets)
    assert losses['discovery_pseudo_count'].item() == 0.

    bad_score = args()
    bad_score.discovery_filter_teacher_old_pseudo = True
    bad_score.discovery_filter_teacher_old_score = 0.
    with pytest.raises(ValueError, match='score'):
        DiscoveryCriterion(base, None, bad_score)

    bad_iou = args()
    bad_iou.discovery_filter_teacher_old_pseudo = True
    bad_iou.discovery_filter_teacher_old_iou = 1.
    with pytest.raises(ValueError, match='IoU'):
        DiscoveryCriterion(base, None, bad_iou)
