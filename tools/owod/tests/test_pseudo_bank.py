"""G1-6-2 persistent pseudo-unknown bank: view geometry, storage, replay and defaults."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from datasets import transforms as T
from models.graph_local.discovery import DiscoveryCriterion
from models.graph_local.pseudo_bank import (PersistentPseudoBank, compose_crop, compose_flip, inject, is_cropped,
                                            record, to_original, to_view)
from util.box_ops import box_cxcywh_to_xyxy

IDENTITY = torch.tensor([1., 0., 1., 0.])


def cxcywh(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_flip_and_crop_round_trip_to_original_frame():
    box = torch.tensor([[.5, .2, .7, .5]])
    view = compose_crop(compose_flip(IDENTITY), (400, 600), (40, 60, 200, 300))
    in_view, keep = to_view(box, view)
    assert keep.all()
    assert torch.allclose(to_original(in_view, view), box, atol=1e-6)
    assert is_cropped(view) and not is_cropped(compose_flip(IDENTITY))


def test_transforms_track_the_same_affine_as_the_boxes():
    image = Image.new('RGB', (600, 400))
    boxes = torch.tensor([[120., 80., 300., 240.]])
    target = dict(boxes=boxes.clone(), labels=torch.tensor([1]), area=torch.tensor([1.]), iscrowd=torch.tensor([0]),
                  view_affine=IDENTITY.clone(), size=torch.tensor([400, 600]))
    image, target = T.hflip(image, target)
    image, target = T.crop(image, target, (40, 60, 300, 400))
    width, height = image.size
    expected = target['boxes'][0] / torch.tensor([width, height, width, height])
    original = torch.tensor([[120 / 600, 80 / 400, 300 / 600, 240 / 400]])
    predicted, keep = to_view(original, target['view_affine'])
    assert keep.all()
    assert torch.allclose(predicted[0], expected, atol=1e-5)


def test_transforms_leave_untracked_targets_unchanged():
    image = Image.new('RGB', (100, 80))
    target = dict(boxes=torch.tensor([[10., 10., 50., 40.]]), labels=torch.tensor([1]),
                  area=torch.tensor([1.]), iscrowd=torch.tensor([0]))
    _, flipped = T.hflip(image, target)
    _, cropped = T.crop(image, target, (0, 0, 40, 40))
    assert 'view_affine' not in flipped and 'view_affine' not in cropped


def test_bank_merges_duplicates_decays_and_respects_capacity():
    bank = PersistentPseudoBank(capacity=2, merge_iou=.7, decay=.5)
    boxes = torch.tensor([[.1, .1, .4, .4], [.11, .1, .41, .4], [.6, .6, .9, .9], [.5, .1, .7, .3]])
    assert bank.write(7, boxes, torch.tensor([.4, .9, .5, .2]), epoch=3) == 2
    kept, scores = bank.read(7, 3)
    assert scores.tolist() == pytest.approx([.9, .5])
    assert torch.equal(kept[0], boxes[1])
    _, later = bank.read(7, 5)
    assert later.tolist() == pytest.approx([.9 * .25, .5 * .25])
    bank.write(7, torch.tensor([[.1, .6, .3, .9]]), torch.tensor([.8]), epoch=5)
    _, merged = bank.read(7, 5)
    assert merged.tolist() == pytest.approx([.8, .225])


def test_bank_state_round_trip_and_setting_lock():
    bank = PersistentPseudoBank()
    bank.write(3, torch.tensor([[.1, .1, .5, .5]]), torch.tensor([.7]), epoch=2)
    clone = PersistentPseudoBank()
    clone.load_state_dict(bank.state_dict())
    assert torch.equal(clone.read(3, 2)[0], bank.read(3, 2)[0])
    with pytest.raises(ValueError, match='settings changed'):
        PersistentPseudoBank(capacity=3).load_state_dict(bank.state_dict())


def make_bank(box=(.2, .2, .6, .6), score=.9):
    bank = PersistentPseudoBank()
    bank.write(1, torch.tensor([box]), torch.tensor([score]), epoch=4)
    return bank


def test_inject_replays_on_best_matching_free_query_only():
    bank = make_bank()
    queries = cxcywh([.4, .4, .4, .4], [.45, .4, .4, .4], [.8, .8, .1, .1])
    free = torch.zeros(3, dtype=torch.bool)
    matched = torch.ones(3, dtype=torch.bool)
    assert inject(bank, 1, 5, IDENTITY, queries, cxcywh(), free, matched) == [(0, pytest.approx(.9 * .98))]
    blocked = free.clone()
    blocked[0] = True
    assert inject(bank, 1, 5, IDENTITY, queries, cxcywh(), blocked, matched)[0][0] == 1
    unmatched = matched.clone()
    unmatched[[0, 1]] = False
    assert inject(bank, 1, 5, IDENTITY, queries, cxcywh(), free, unmatched) == []


def test_inject_reapplies_known_object_exclusion_and_view_visibility():
    bank = make_bank()
    queries = cxcywh([.4, .4, .4, .4])
    free, matched = torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)
    assert inject(bank, 1, 5, IDENTITY, queries, cxcywh([.4, .4, .4, .4]), free, matched) == []
    cropped_away = compose_crop(IDENTITY, (400, 600), (0, 450, 400, 150))
    assert inject(bank, 1, 5, cropped_away, queries, cxcywh(), free, matched) == []


def test_record_stores_original_frame_and_skips_crop_truncated_boxes():
    bank = PersistentPseudoBank()
    view = compose_crop(compose_flip(IDENTITY), (400, 600), (40, 60, 200, 300))
    pred = cxcywh([.5, .5, .2, .2], [.1, .5, .2, .2])
    weights = torch.tensor([.6, .8])
    assert record(bank, 9, 2, view, pred, torch.tensor([0, 1]), weights) == 1
    stored, scores = bank.read(9, 2)
    assert scores.tolist() == pytest.approx([.6])
    again, keep = to_view(stored, view)
    assert keep.all()
    assert torch.allclose(again, box_cxcywh_to_xyxy(pred[:1]), atol=1e-5)
    assert record(bank, 9, 2, IDENTITY, pred, torch.tensor([1]), weights) == 2
    assert record(bank, 8, 2, IDENTITY, pred, torch.tensor([], dtype=torch.long), weights) == 0


def harness(bank):
    return SimpleNamespace(bank=bank, epoch=5)


def test_criterion_replay_marks_pseudo_and_keeps_other_slots_unchanged():
    bank = make_bank()
    outputs = dict(pred_boxes=cxcywh([.4, .4, .4, .4], [.8, .8, .1, .1]).unsqueeze(0))
    targets = [dict(image_id=torch.tensor([1]), view_affine=IDENTITY.clone(), boxes=cxcywh())]
    candidates = dict(matches=torch.tensor([[0, 1]]), weights=torch.zeros(1, 2))
    positive = torch.zeros(1, 2, dtype=torch.bool)
    pseudo = torch.zeros(1, 2, dtype=torch.bool)
    confidence = candidates['weights']
    injected = DiscoveryCriterion.replay_bank(harness(bank), outputs, targets, candidates, positive, pseudo, confidence)
    assert injected == 1
    assert pseudo.tolist() == [[True, False]]
    assert confidence[0, 0].item() == pytest.approx(.9 * .98)
    assert confidence[0, 1].item() == 0


def test_criterion_replay_records_only_mined_boxes_not_replayed_ones():
    bank = PersistentPseudoBank()
    outputs = dict(pred_boxes=cxcywh([.4, .4, .4, .4], [.8, .8, .1, .1]).unsqueeze(0))
    targets = [dict(image_id=torch.tensor([2]), view_affine=IDENTITY.clone(), boxes=cxcywh())]
    candidates = dict(matches=torch.tensor([[0, 1]]), weights=torch.tensor([[.7, 0.]]))
    pseudo = torch.tensor([[True, False]])
    DiscoveryCriterion.replay_bank(harness(bank), outputs, targets, candidates,
                                   torch.zeros(1, 2, dtype=torch.bool), pseudo, candidates['weights'])
    stored, scores = bank.read(2, 5)
    assert len(stored) == 1 and scores.tolist() == pytest.approx([.7])
