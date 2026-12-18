from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.diagnostics.trace_m_task1_unknown_misses import CAUSES, attribute_miss, decision


@pytest.mark.parametrize(
    'ious,queries,labels,emitted,native_match,cause',
    [
        ([.49, .20], [0], [91], {0}, False, 'no_candidate'),
        ([.10, .75], [0], [91], {0}, False, 'low_rank'),
        ([.75, .10], [0], [91], {1}, True, 'duplicate_suppressed'),
        ([.75, .10], [0], [91], {1}, False, 'duplicate_suppressed'),
        ([.75, .10], [0, 1], [5, 91], {1}, False, 'wrong_class_first'),
        ([.75, .10], [0, 1], [5, 91], {0}, False, 'wrong_class_first'),
    ],
)
def test_attributes_each_miss_once(ious, queries, labels, emitted, native_match, cause):
    row = attribute_miss(np.array(ious), np.array(queries), np.array(labels),
                         emitted, [1, 2], native_match, .5)
    assert row['cause'] == cause


def test_ties_and_assignment_conflicts_are_exposed():
    args = np.array([0]), np.array([91]), {0}, [1], False, .5
    cut = attribute_miss(np.array([.5]), *args)
    assert cut['cause'] == 'low_rank' and cut['only_threshold_ties']
    conflict = attribute_miss(np.array([.75]), *args)
    assert conflict['cause'] == 'low_rank' and conflict['voc_assignment_conflict']


def test_requires_same_dominant_cause_and_checks_unresolved_rank():
    def panel(none, rank, unresolved=0):
        counts = dict.fromkeys(CAUSES, 0)
        counts.update(no_candidate=none, low_rank=rank)
        return dict(miss_counts=counts, low_rank_unresolved=unresolved)

    assert decision({'a': panel(20, 10), 'b': panel(11, 10)})['cause'] == 'no_candidate'
    assert decision({'a': panel(20, 10), 'b': panel(10, 20)})['cause'] is None
    assert decision({'a': panel(10, 20, 11), 'b': panel(10, 20)})['cause'] is None


def test_rank_precision_uses_voc_assignments_and_prediction_count():
    coco = SimpleNamespace(
        imgs={1: {'owod_source_id': 'image'}},
        imgToAnns={1: [
            dict(id=10, category_id=7, voc_bbox=[21, 21, 30, 30], difficult=1),
            dict(id=20, category_id=7, voc_bbox=[1, 1, 10, 10], difficult=0),
        ]},
    )
    predictions = {1: dict(
        scores=torch.tensor([.9, .8, .7]), labels=torch.tensor([91, 91, 91]),
        boxes=torch.tensor([[20, 20, 30, 30], [0, 0, 10, 10], [0, 0, 10, 10]]),
    )}
    evaluation = dict(image_source_ids=['image'], iou_threshold=.5, ap_mode='integral', wi_recall=.8)
    result = evaluate_author_benchmark(predictions, coco, [1], [], [1], evaluation,
                                       include_matched_ids=True, include_unknown_rank_precision=True)
    assert result['matched_annotation_ids'][-1] == [20]
    assert result['unknown_rank_precision'] == [
        dict(rank=1, true_positives=0, false_positives=0, ignored=1, precision=0.),
        dict(rank=3, true_positives=1, false_positives=1, ignored=1, precision=1 / 3),
    ]
    assert result['unknown_precision'] == 1 / 3
