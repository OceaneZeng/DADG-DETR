"""Training-only split, lineage, and no-leak checks with disposable fixtures."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.owod import training_panels as panels
from tools.owod.protocol import file_sha256
from tools.owod.strict_setting import valid_10plus3_layout


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def payload(names):
    return dict(images=[dict(id=i, owod_source_id=n, file_name=n+'.jpg') for i, n in enumerate(names)],
                annotations=[dict(id=i, image_id=i, category_id=1, bbox=[0, 0, 8, 9], difficult=0)
                             for i, _ in enumerate(names)])


class IsolationTests(unittest.TestCase):
    def test_task2_comparison_reuses_only_the_bound_stage0_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gnn = root / 'gnn' / 'stage_0'
            first = dict(phase='calibration', stage=0, output_dir=str(gnn))
            prepared = panels.write_once(root / 'benchmark_plan.json', dict(runs=[first]))
            receipt = dict(gnn_sha256=digest('stage0'), source_sha256=panels.PARENT)
            panels.write_once(gnn / 'panel_calibration.json', receipt)
            ref = root / 'benchmark_plan_1x2.json'
            common = dict(**panels.SCOPE, protocol='m-owodb', panel_parent_sha256=panels.PARENT,
                          manifest_sha256=digest('manifest'), panel_sha256=digest('seal'),
                          backbone_weights_sha256=panels.DINO, panel_layout={'world_size': 1},
                          task1_reused={'epoch': 10}, full_10plus3={'method': 'discovery'})
            ref_sha = panels.write_once(ref, dict(**common, prepared_panel_plan_sha256=prepared, runs=[first]))
            branch = dict(reference_plan=str(ref), reference_sha256=ref_sha,
                          reused_stage0_gnn=str(gnn / 'gnn_stage0.pt'))
            plan = dict(**common, task2_comparison=branch,
                        runs=[dict(stage=1, phase='increment', epochs=10),
                              dict(stage=1, phase='finetune', epochs=3)])
            args = SimpleNamespace(output_dir=root / 'comparison')
            with patch.object(panels, 'calibration_record', return_value=receipt) as check:
                panels.verify_task2_reference(plan, args)
                self.assertEqual(branch['gnn_sha256'], receipt['gnn_sha256'])
                check.return_value = dict(receipt, gnn_sha256=digest('wrong'))
                with self.assertRaisesRegex(ValueError, 'GNN'):
                    panels.verify_task2_reference(plan, args)
            self.assertEqual(file_sha256(ref), ref_sha)

    def test_panel_single_gpu_keeps_effective_batch_two(self):
        self.assertTrue(valid_10plus3_layout(True, 1, 2))
        self.assertTrue(valid_10plus3_layout(True, 2, 1))
        self.assertFalse(valid_10plus3_layout(True, 1, 1))
        self.assertFalse(valid_10plus3_layout(False, 1, 2))

    def test_prepared_gnn_keeps_original_plan_and_is_pretraining_only(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'benchmark_plan.json'
            gnn = path.parent / 'gnn' / 'stage_0'
            first = dict(kind='calibration', stage=0, output_dir=str(gnn))
            original = dict(protocol='m-owodb', panel_parent_sha256=panels.PARENT, panel_sha256=digest('seal'),
                            runs=[first, dict(epochs=10)])
            key = panels.write_once(path, original)
            args = SimpleNamespace(prepared_panel_plan_sha256=key, training_panels=['seal', digest('seal')])
            single = dict(prepared_panel_plan_sha256=key, runs=[first])
            receipt = dict(plan_sha256=key, gnn_sha256=digest('gnn'))
            panels.write_once(gnn / 'panel_calibration.json', receipt)
            with patch.object(panels, 'calibration_record', return_value=receipt) as checked:
                panels.verify_prepared_calibration(path, original, single, args)
                checked.assert_called_once_with(first, path, args)
                self.assertEqual(key, file_sha256(path))
                checked.return_value = dict(receipt, gnn_sha256=digest('changed'))
                with self.assertRaisesRegex(ValueError, 'GNN changed'):
                    panels.verify_prepared_calibration(path, original, single, args)
                (path.parent / 'stage_1').mkdir()
                with self.assertRaisesRegex(ValueError, 'training has started'):
                    panels.verify_prepared_calibration(path, original, single, args)

    def test_cross_protocol_transitive_aliases(self):
        groups = panels.identity_groups({'m': {'abc': digest('one'), 'xyz': digest('one')},
                                         's': {'abc': digest('two'), 'dup': digest('two')}})
        with self.assertRaises(ValueError):
            panels.separate({'xyz'}, {'dup'}, groups, 'byte alias')
        with self.assertRaises(ValueError):
            panels.separate({'abc'}, {'abc'}, groups, 'same ID')

    def test_missing_digest_cannot_pass(self):
        with self.assertRaises(ValueError):
            panels.identity_groups({'m': {'a': None}})

    def test_legacy_memory_conflicts_removed_without_refill(self):
        groups = panels.identity_groups({'m': {'held': digest('a'), 'same': digest('a'), 'ok': digest('b')}})
        source = payload(['ok', 'held', 'same'])
        with patch.object(panels, '_validate_payload') as checked:
            train, removed = panels.filtered(source, [1], groups, {'held'})
            checked.assert_called_once()
        self.assertEqual(removed, ['held', 'same'])
        self.assertEqual(panels.source_ids(train), {'ok'})
        self.assertEqual(len(train['annotations']), 1)
        self.assertEqual(len(source['images']), 3)

    def test_deterministic_draw_excludes_parent_and_memory(self):
        names = ['fit', 'memory', 'a', 'b', 'b_alias', 'c', 'd']
        inv = {n: digest(n) for n in names}
        inv['b_alias'] = inv['b']
        groups = panels.identity_groups({'m': inv})
        blocked = {groups[n] for n in ('fit', 'memory')}
        draw = panels.draw(payload(names), 4, [1], 42, blocked, groups)
        self.assertEqual(draw, panels.draw(payload(names[::-1]), 4, [1], 42, blocked, groups))
        self.assertFalse({'fit', 'memory'} & draw)
        self.assertEqual(len({groups[n] for n in draw}), 4)

    def test_readback_rejects_shared_training_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {}
            for key, sid in [('train', 'one'), ('known', 'two')]:
                files[key] = dict(path=key, sha256=panels.write_once(root/key, payload([sid])))
            spec = dict(protocols={'m': [dict(files=files, sizes={'train': 1, 'known': 1})]}, isolation={})
            inv = {'m': {'one': digest('x'), 'two': digest('x')}}
            with self.assertRaisesRegex(ValueError, 'leaking'):
                panels.audit_export(root, spec, panels.identity_groups(inv), inv)

    def test_training_manifest_never_resolves_author_files(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'fixture'/'split_manifest.json'
            record = dict(classes=[1], active_classes=[1], unknown_classes=[2],
                          files=dict(increment_train='train.json', full_val='forbidden'),
                          sha256=dict(increment_train=digest('train')))
            doc = dict(protocol='fixture', schema_version=3, official_annotations=True, stages=[record],
                       image_root='images', category_order_source_ids=[1, 2], splits={'t1_train': ['abc']},
                       split_hashes={'t1_train': panels.split_digest(['abc'])},
                       evaluation=dict(protocol='fixture', task_class_ids=[[1], [2]], ap_mode='integral',
                                       wi_recall=.8, iou_threshold=.5, image_source_ids=['forbidden']))
            token = panels.write_once(path, doc)
            with patch.dict(panels.MANIFESTS, fixture=token):
                data = panels.source_manifest(path)
            self.assertNotIn('forbidden', str(data))
            self.assertEqual(set(data['stages'][0]['sources']), {'increment_train'})

    def test_wrong_parent_or_missing_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'test-parent'
            path.write_bytes(b'temporary')
            with self.assertRaisesRegex(ValueError, 'Changed'):
                panels.verify_parent(path, {})
            args = SimpleNamespace(epochs=10, owod_stage=0, owod_phase='increment', owod_protocol='m-owodb',
                                   owod_screening_sha256=panels.SCREEN, backbone_weights_sha256=panels.DINO,
                                   screen_within_class_rank=True, batch_size=2, seed=42)
            cp = dict(args=args, epoch=9, optimizer=dict(state={1: {'step': 74480}}))
            with patch.object(panels, 'PARENT', file_sha256(path)):
                panels.verify_parent(path, cp)
                cp['optimizer']['state'][1]['step'] = 74479
                with self.assertRaisesRegex(ValueError, 'steps'):
                    panels.verify_parent(path, cp)

    def test_seal_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)/'seal.json'
            panels.write_once(out, {'key': 1})
            with self.assertRaises(ValueError):
                panels.write_once(out, {'key': 2})
            self.assertEqual(json.loads(out.read_text()), {'key': 1})


if __name__ == '__main__':
    unittest.main()
