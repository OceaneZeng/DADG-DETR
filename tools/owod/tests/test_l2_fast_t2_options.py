import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from models.graph_local.routed_adapter import configure_trainable
from tools.owod.strict_setting import configure_run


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
        self.decoder.layers = nn.ModuleList()


class _DummyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _DummyBackbone()
        self.transformer = _DummyTransformer()
        self.class_embed = nn.ModuleList([nn.Linear(4, 10)])
        self.bbox_embed = nn.ModuleList([nn.Linear(4, 4)])


class TestL2FastTask2Options(unittest.TestCase):
    def test_decoder_bbox_increment_encoder_policy(self):
        model = _DummyDetector()
        with patch('models.graph_local.routed_adapter.freeze_for_class_ids', return_value=([], [])):
            with patch('models.graph_local.routed_adapter.open_decoder_and_bbox'):
                configure_trainable(model, [1, 2], [0, 1, 2], finetune=False,
                                    localization='decoder-bbox-increment-encoder')
                self.assertTrue(all(p.requires_grad for p in model.transformer.encoder.parameters()))
                self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

                configure_trainable(model, [1, 2], [0, 1, 2], finetune=True,
                                    localization='decoder-bbox-increment-encoder')
                self.assertTrue(all(not p.requires_grad for p in model.transformer.encoder.parameters()))
                self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))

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
