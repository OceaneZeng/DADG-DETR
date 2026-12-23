"""The finetune ablation must leave increment mining and known targets intact."""
import pytest
import torch

from main import get_args_parser
from models.deformable_detr import SetCriterion
from models.graph_local.discovery import DiscoveryCriterion
from models.graph_local.tests.test_discovery import args, evidence
from models.matcher import HungarianMatcher
from tools.owod import run_benchmark
from tools.owod.tests.test_discovery_v7 import inputs


FLAG = '--disable-finetune-pseudo-unknown'


def test_plan_changes_only_finetune_commands(inputs):
    inputs.task1_only = False
    control = run_benchmark.build_plan(inputs)['runs']
    inputs.disable_finetune_pseudo_unknown = True
    ablation = run_benchmark.build_plan(inputs)['runs']
    assert len(control) == len(ablation)
    assert sum(run['phase'] == 'finetune' for run in control) == 3
    for original, variant in zip(control, ablation):
        assert FLAG not in original['command']
        assert variant['command'].count(FLAG) == int(original['phase'] == 'finetune')
        assert [v for v in variant['command'] if v != FLAG] == original['command']


@pytest.mark.parametrize('phase', ['increment', 'finetune'])
def test_pseudo_targets_only_disabled_in_finetune(phase):
    outputs, targets = evidence()

    def forward(*flags):
        cli = get_args_parser().parse_args(['--owod-phase', phase, *flags])
        cfg = args()
        cfg.owod_phase = cli.owod_phase
        cfg.disable_finetune_pseudo_unknown = cli.disable_finetune_pseudo_unknown
        cfg.discovery_background_negative = True
        base = SetCriterion(7, HungarianMatcher(), {}, ['labels', 'boxes'])
        base.active_class_ids = [1]
        criterion = DiscoveryCriterion(base, None, cfg)
        criterion.epoch = 2
        losses = criterion(outputs, targets)
        return losses, criterion.evidence[1].tolist()

    control, labels = forward()
    changed, new_labels = forward(FLAG)
    assert control['discovery_pseudo_count'] == 1 and labels == [1, -1]
    if phase == 'increment':
        assert new_labels == labels
        torch.testing.assert_close(changed, control, rtol=0, atol=0)
    else:
        assert new_labels == [1]
        assert changed['discovery_pseudo_count'] == changed['discovery_pseudo_weight_sum'] == 0
        assert changed['discovery_novelty_background_fraction'] > 0
        for key in ('loss_ce', 'loss_bbox', 'loss_giou', 'discovery_novelty_background_fraction'):
            torch.testing.assert_close(changed[key], control[key], rtol=0, atol=0)
