"""Exercise Task 2 CLI, sealed data routing and checkpoint lineage on CPU."""
from copy import copy
from pathlib import Path

import pytest

from main import get_args_parser
from tools.owod import l2_confirm as confirm, training_panels as panels
from tools.owod.benchmark_spec import split_digest
from tools.owod.protocol import file_sha256
from tools.owod.screening_data import experiment_files
from tools.owod.strict_setting import FORMAL, configure_run, project_schedule, validate_checkpoint
from tools.owod.tests.test_protocol import write_fixture


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    # No evaluation files or proxy are present in this miniature protocol.
    tag = 's-owodb'
    manifest = tmp_path / tag / 'split_manifest.json'
    ids = dict(increment_train=['11'], train=['12'], known=['14', '13'])
    files = {}
    for role, names in ids.items():
        path = tmp_path / (role + '.json')
        write_fixture(path, [2] if role == 'increment_train' else [1, 2], names)
        files[role] = dict(path=path.name, sha256=file_sha256(path))
    splits = dict(t1_train=['10'], t2_train=ids['increment_train'], t2_ft=ids['train'])
    meta = dict(files={k: v['path'] for k, v in files.items()}, sha256={k: v['sha256'] for k, v in files.items()})
    stages = [dict(**meta, classes=[1], active_classes=[1], unknown_classes=[2]),
              dict(**meta, classes=[2], active_classes=[1, 2], unknown_classes=[])]
    doc = dict(protocol=tag, schema_version=3, official_annotations=True, category_order_source_ids=[1, 2],
               stages=stages, image_root=str(tmp_path), splits=splits,
               split_hashes={k: split_digest(v) for k, v in splits.items()},
               evaluation=dict(protocol=tag, task_class_ids=[[1], [2]], ap_mode='voc07', wi_recall=.8, iou_threshold=.5))
    manifest_hash = panels.write_once(manifest, doc)
    monkeypatch.setitem(panels.MANIFESTS, tag, manifest_hash)
    monkeypatch.setattr(confirm, 'BUDGET', dict(known=2, increment_train=1))
    sizes = {k: len(v) for k, v in ids.items()}
    entry = dict(files=files, sizes=sizes, removed=dict(increment_train=[], train=[]))
    bank = dict(files=dict(increment_train=dict(path='bank.json', sha256=panels.write_once(tmp_path / 'bank.json', {}))))
    isolation = dict(identity_overlap=0, sha256_overlap=0, calibration_overlap=0, memory_overlap=0)
    parent = dict(**panels.SCOPE, kind=panels.KIND, manifest_sha256=panels.MANIFESTS, seed=42,
                  protocols={tag: [bank, entry]}, isolation=isolation)
    panel_hash = panels.write_once(tmp_path / 'parent.json', parent)
    monkeypatch.setattr(confirm, 'PANEL_SHA256', panel_hash)
    common = dict(**panels.SCOPE, kind='l2_confirm_task2', version=2, stage=1, seed=42, parent_panel_sha256=panel_hash)
    spec = dict(**common, **meta, protocol=tag, parent_manifest_sha256=manifest_hash, sizes=sizes,
                parent_files=files, heldout_source_ids=sorted(ids['known']),
                source_order_sha256={k: split_digest(v) for k, v in ids.items()})
    subset = panels.write_once(tmp_path / 'subset.json', spec)
    ref = dict(path='subset.json', sha256=subset, sizes=sizes)
    seal_hash = panels.write_once(tmp_path / 'seal.json', dict(**common, protocols={tag: ref}))
    monkeypatch.setattr(confirm, 'V2_SHA256', seal_hash)
    monkeypatch.setattr(panels, 'DINO', panels.write_once(tmp_path / 'dino', b'backbone'))
    (tmp_path / 'gnn').touch()

    def parse(phase='increment', localization='decoder-bbox'):
        inc = phase == 'increment'
        epochs = '10' if inc else '3'
        flags = ['--teacher-completion', '--teacher-old-class-ids', '1'] if inc else ['--disable-finetune-pseudo-unknown']
        args = get_args_parser().parse_args([
            '--training-panels', str(tmp_path / 'parent.json'), panel_hash, '--full-10plus3',
            '--l2-confirm-seal', str(tmp_path / 'seal.json'), seal_hash, '--owod-manifest', str(manifest),
            '--owod-stage', '1', '--owod-phase', phase, '--owod-recipe', 'ow-detr-paper', '--owod-discovery',
            '--graph-routed-adapter', '--instance-mode', 'matched', '--discovery-scoring', 'focal',
            '--graph-localization', localization, '--graph-gnn-checkpoint', str(tmp_path / 'gnn'),
            '--backbone-weights', str(tmp_path / 'dino'), '--pretrained', 'parent.pth', '--num_queries', '100',
            '--epochs', epochs, '--lr_drop', epochs, '--eval_interval', epochs, '--lr', '5e-5' if inc else '1.5e-5',
            '--lr_backbone', '5e-6' if inc else '5e-7', *flags])
        args.world_size = 1
        return args
    return parse


@pytest.mark.parametrize('localization', ['decoder-bbox', 'decoder-bbox-increment-encoder'])
def test_sealed_task2_chain(sealed, tmp_path, localization):
    inc, ft = (sealed(phase, localization) for phase in ('increment', 'finetune'))
    for args in (inc, ft):
        configure_run(args)
        assert args.l2_confirm_subset_sha256 == file_sha256(tmp_path / 'subset.json')
        assert args.owod_screening_sha256 == confirm.PANEL_SHA256
        assert args.owod_evaluation['image_source_ids'] == ['14', '13']
        assert args.owod_evaluation['known_only_screening'] and args.author_test_evaluations == 0
        assert Path(args.val_ann) == tmp_path / 'known.json'
    _, roles = experiment_files(inc, 1)
    assert Path(inc.train_ann) == roles['increment_train'] and Path(ft.train_ann) == roles['train']
    assert experiment_files(inc, 0)[1] == {'increment_train': tmp_path / 'bank.json'}
    assert inc.teacher_completion and ft.disable_finetune_pseudo_unknown and not ft.teacher_completion

    parent = copy(inc)
    parent.owod_stage, parent.graph_localization = 0, 'frozen'
    del parent.l2_confirm_seal, parent.l2_confirm_seal_sha256, parent.l2_confirm_subset_sha256
    validate_checkpoint(inc, dict(args=parent, epoch=9))
    inc.graph_adapter_specs = [dict(stage=1, class_ids=[2], old_ids=[1], rank=inc.graph_adapter_rank,
                                    last_n=inc.graph_adapter_last_n, risk_beta=inc.graph_risk_beta)]
    validate_checkpoint(ft, dict(args=inc, epoch=9))
    ft.graph_adapter_specs = inc.graph_adapter_specs
    for args in (inc, ft):
        validate_checkpoint(args, dict(args=copy(args), epoch=0), resume=True)
    for field in ('l2_confirm_seal_sha256', 'l2_confirm_subset_sha256'):
        other = copy(inc)
        setattr(other, field, None)
        with pytest.raises(ValueError, match=field):
            validate_checkpoint(ft, dict(args=other, epoch=9))
        with pytest.raises(ValueError, match=field):
            validate_checkpoint(inc, dict(args=other, epoch=0), resume=True)


@pytest.mark.parametrize('name', ['parent.json', 'seal.json', 'subset.json', 'increment_train.json', 'known.json', 'train.json'])
def test_reject_changed_seal_or_role(sealed, tmp_path, name):
    with (tmp_path / name).open('ab') as f:
        f.write(b' ')
    with pytest.raises(ValueError, match='Changed or missing sealed input'):
        configure_run(sealed())


@pytest.mark.parametrize('phase,field,value', [
    ('increment', 'epochs', 8), ('increment', 'lr_drop', 8), ('finetune', 'eval_interval', 1),
    ('finetune', 'epochs', 20), ('finetune', 'disable_finetune_pseudo_unknown', False),
    ('increment', 'l2_fast_subset', 'fast.json'), ('increment', 'val_ann', 'test.json'),
])
def test_reject_different_budget_or_source(sealed, phase, field, value):
    args = sealed(phase)
    setattr(args, field, value)
    with pytest.raises(ValueError, match='L2-Confirm|G1-6-11'):
        configure_run(args)


def test_formal_default_has_no_confirm_fields():
    args = get_args_parser().parse_args(['--g1-6-11'])
    assert not hasattr(args, 'l2_confirm_seal')
    assert project_schedule(args) == FORMAL
