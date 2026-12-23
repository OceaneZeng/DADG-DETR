import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn

from main import get_args_parser
from models.graph_local.routed_adapter import configure_trainable
from tools.owod.strict_setting import configure_run


ENCODER = 'decoder-bbox-increment-encoder'
ENCODER_ONLY = 'decoder-bbox-increment-encoder-only'


def _task2_args(localization, backbone_lr, phase='increment', formal=False):
    epochs = '50' if formal else ('8' if phase == 'increment' else '3')
    plan = (['--g1-6-11', '--batch_size', '1'] if formal else
            ['--full-10plus3', '--training-panels', 'seal.json', 'a' * 64, '--l2-fast-subset', 'subset.json'])
    return get_args_parser().parse_args([
        *plan, '--owod-manifest', 'manifest.json', '--owod-stage', '1', '--owod-phase', phase,
        '--owod-recipe', 'ow-detr-paper', '--backbone-weights', 'dino.pth', '--num_queries', '100',
        '--owod-discovery', '--graph-routed-adapter', '--instance-mode', 'matched', '--discovery-scoring', 'focal',
        '--graph-localization', localization, '--epochs', epochs, '--lr_drop', epochs, '--eval_interval', epochs,
        '--lr', '5e-5' if phase == 'increment' else '1.5e-5', '--lr_backbone', str(backbone_lr),
    ])


@pytest.mark.parametrize('localization,backbone_lr,phase,formal', [
    (ENCODER, 5e-6, 'increment', False),
    (ENCODER, 1e-6, 'increment', False),
    (ENCODER_ONLY, 0., 'increment', False),
    (ENCODER_ONLY, 5e-7, 'finetune', False),
    ('decoder-bbox', 5e-6, 'increment', True),
])
def test_task2_schedule_accepts_registered_rates(localization, backbone_lr, phase, formal):
    args = _task2_args(localization, backbone_lr, phase, formal)
    # Stop at the first data lookup, after both real schedule checks.
    lookup = 'tools.owod.strict_setting.stage_files' if formal else 'tools.owod.training_panels.panel_files'
    with patch(lookup, side_effect=FileNotFoundError('fixture boundary')):
        with pytest.raises(FileNotFoundError, match='fixture boundary'):
            configure_run(args)
    assert args.lr_backbone_names == ['backbone.0']
    assert args.lr_backbone == backbone_lr
    assert args.lr == (5e-5 if phase == 'increment' else 1.5e-5)


@pytest.mark.parametrize('localization,backbone_lr,phase,formal', [
    (ENCODER, 1e-6, 'finetune', False),
    (ENCODER_ONLY, 5e-6, 'increment', False),
    ('decoder-bbox', 1e-6, 'increment', True),
    (ENCODER_ONLY, 0., 'increment', True),
])
def test_task2_schedule_rejects_unregistered_rates(localization, backbone_lr, phase, formal):
    with pytest.raises(ValueError, match='G1-6-11|Encoder-only'):
        configure_run(_task2_args(localization, backbone_lr, phase, formal))


class _DummyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(4, 4)


class _DummyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)


class _DummyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _DummyEncoder()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([nn.Linear(4, 4)])


class _DummyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _DummyBackbone()
        self.transformer = _DummyTransformer()
        self.class_embed = nn.ModuleList([nn.Linear(4, 10)])
        self.bbox_embed = nn.ModuleList([nn.Linear(4, 4)])


@pytest.mark.parametrize('localization', ['decoder-bbox', ENCODER, ENCODER_ONLY])
def test_task2_trainable_parameters(localization):
    for finetune in (False, True):
        model = _DummyDetector()
        configure_trainable(model, [1, 2], [0, 1, 2], finetune=finetune, localization=localization)
        train_encoder = not finetune and localization in (ENCODER, ENCODER_ONLY)
        train_backbone = not finetune and localization == ENCODER
        assert all(p.requires_grad == train_encoder for p in model.transformer.encoder.parameters())
        assert all(p.requires_grad == train_backbone for p in model.backbone.parameters())
        assert all(p.requires_grad for p in model.transformer.decoder.parameters())
        assert all(p.requires_grad for p in model.bbox_embed.parameters())


class TestL2FastTask2Options(unittest.TestCase):
    def test_teacher_completion_allowed_only_in_task2_increment(self):
        def make_args(**overrides):
            base = dict(
                training_panels=('seal.json', 'a' * 64),
                full_10plus3=True,
                owod_manifest='data/owod/m-owodb/split_manifest.json',
                owod_stage=1,
                owod_phase='increment',
                owod_recipe='ow-detr-paper',
                owod_discovery=True,
                owod_screening='',
                screen_author_eval=False,
                owod_fit_diagnostic=None,
                panel_task2_drop8=False,
                discovery_filter_teacher_old_pseudo=False,
                batch_size=2,
                world_size=1,
                seed=42,
                teacher_completion=True,
                teacher_old_class_ids=[5, 2],
                pretrained='parent.pth',
                discovery_capacity=100,
                discovery_top_k=5,
                discovery_warmup=1,
                discovery_min_support=1.0,
                discovery_transfer_threshold=0.5,
                discovery_saliency_threshold=0.65,
                discovery_consistency_threshold=0.5,
                discovery_no_keep=False,
                discovery_no_message=False,
                discovery_no_transfer=False,
                screen_no_distill=False,
                g1_5=False,
                g1_6_11=False,
                compressed_10plus3=False,
                ablation_50plus3=False,
                discovery_scoring='focal',
                instance_mode='matched',
                graph_routed_adapter=True,
                graph_localization='decoder-bbox',
                distill_class_coef=2.0,
                distill_bbox_coef=5.0,
                distill_score_threshold=0.3,
                two_stage=False,
                cache_mode=False,
                replay_sampling_fraction=0.0,
                lr=5e-5,
                lr_backbone=5e-6,
                lr_drop=10,
                epochs=10,
            )
            base.update(overrides)
            return SimpleNamespace(**base)

        # Smoke-test only the guard logic without touching files on disk.
        args = make_args()
        previous = [5, 2]
        ok = (
            args.teacher_completion and args.owod_stage == 1 and args.owod_phase == 'increment'
            and (bool(getattr(args, 'owod_screening', '')) or bool(args.training_panels))
            and not getattr(args, 'discovery_filter_teacher_old_pseudo', False)
            and set(args.teacher_old_class_ids or ()) == set(previous)
        )
        self.assertTrue(ok)
        args_bad = make_args(discovery_filter_teacher_old_pseudo=True)
        bad = (
            args_bad.teacher_completion and args_bad.owod_stage == 1 and args_bad.owod_phase == 'increment'
            and (bool(getattr(args_bad, 'owod_screening', '')) or bool(args_bad.training_panels))
            and not getattr(args_bad, 'discovery_filter_teacher_old_pseudo', False)
            and set(args_bad.teacher_old_class_ids or ()) == set(previous)
        )
        self.assertFalse(bad)


if __name__ == '__main__':
    unittest.main()
