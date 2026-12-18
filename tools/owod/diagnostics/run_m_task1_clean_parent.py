"""Train a full-20-class M Task 1 parent and calibrate its stage-0 GNN."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys

from filelock import FileLock
import torch

from datasets import build_dataset
from main import get_args_parser, load_local_checkpoint, main as train_detector
from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.calibrate_interference_gnn import get_parser as calibration_parser
from tools.owod.gnn_calibration import set_seed
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_m_task1_known_iou_quality import model_fingerprint
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run


ARMS = {'control': None, 'novelty_only': .5}
PARENT_BUDGETS = {'G1-4a': 4, 'G1-4c': 10}


def training_args(plan, arm, output, device):
    manifest = verified(plan['manifest'])
    screen = verified(plan['screening'])
    backbone = verified(plan['backbone'])
    image_root = resolve_image_root(manifest, read_json(manifest))
    budget = plan['budget']
    args = get_args_parser().parse_args([
        '--owod-manifest', str(manifest), '--owod-stage', '0', '--owod-phase', 'increment',
        '--owod-recipe', 'ow-detr-paper', '--owod-screening', str(screen), '--owod-discovery',
        '--instance-mode', plan.get('instance_mode', 'legacy'),
        '--discovery-scoring', 'focal', '--discovery-warmup', '1', '--backbone-weights', str(backbone),
        '--coco_path', str(image_root),
        '--device', device, '--output_dir', str(output / arm / 'increment'),
        '--epochs', str(budget['epochs']), '--lr_drop', str(budget['epochs']),
        '--lr', '5e-5', '--lr_backbone', '5e-6', '--batch_size', str(budget['batch']),
        '--seed', str(budget['seed']), '--eval_interval', str(budget['epochs']), '--num_workers', '2',
        '--num_classes', '91', '--backbone', 'resnet50', '--num_queries', '100', '--dim_feedforward', '1024',
        '--activation-checkpointing',
    ])
    args.discovery_ambiguous_objectness_weight = 1.
    args.discovery_duplicate_novelty_iou = ARMS[arm]
    return args


def calibration_args(args, checkpoint, output, device):
    return ['--checkpoint', str(checkpoint), '--manifest', args.owod_manifest,
            '--owod-screening', args.owod_screening, '--stage', '0', '--output-dir', str(output),
            '--seed', str(args.seed), '--device', device, '--num_workers', str(args.num_workers),
            '--last-decoder-layers', str(args.graph_adapter_last_n), '--probe-rank', str(args.graph_adapter_rank)]


def preflight_arm(plan, arm, output, *, args=None):
    if args is None:
        args = training_args(plan, arm, output, 'cpu')
    configure_run(args)
    train, valid = (read_json(Path(path)) for path in (args.train_ann, args.val_ann))
    known = args.owod_known_class_ids
    labels = Counter(ann['category_id'] for ann in train['annotations'] if not ann.get('difficult', 0))
    ckpt = Path(args.output_dir) / 'checkpoint.pth'
    graph = calibration_parser().parse_args(calibration_args(args, ckpt, output / arm / 'gnn', 'cpu'))
    if (known != plan['active_classes'] or set(labels) != set(known) or args.owod_previous_class_ids
            or len(train['images']) != plan['fit_images'] or len(valid['images']) != plan['holdout_images']
            or args.screen_author_eval or not args.owod_evaluation['known_only_screening']
            or graph.stage != 0 or graph.source_limit != 0):
        raise ValueError('The full Task 1 screening or calibration contract changed')
    image_root = Path(args.owod_image_root)
    if any(not (image_root / row['file_name']).is_file() for data in (train, valid) for row in data['images']):
        raise FileNotFoundError('The remote sealed Task 1 image roster is incomplete')
    for split, expected in (('train', train), ('val', valid)):
        dataset = build_dataset(image_set=split, args=args)
        if set(dataset.ids) != {row['id'] for row in expected['images']}:
            raise ValueError(f'The {split} loader differs from the sealed Task 1 image roster')
    set_seed(args.seed)
    model, criterion, post = build(args)
    if not model.known_ids == criterion.known_ids == criterion.base.active_class_ids == post['bbox'].known_ids == known:
        raise ValueError('The initialized detector lost Task 1 category coverage')
    if args.instance_mode == 'matched' and (args.discovery_version != 10
            or model.instance_mode != 'matched' or not criterion.train_instance_projection):
        raise ValueError('The matched Task 1 instance projection is missing or frozen')
    return dict(model_sha256=model_fingerprint(model), fit_sha256=file_sha256(Path(args.train_ann)),
                holdout_sha256=file_sha256(Path(args.val_ann)), class_count=len(known))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--arm', choices=tuple(ARMS))
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    output = cli.output.resolve()
    budget = plan['budget']
    roadmap_id = plan['roadmap_id']
    if plan.get('instance_mode', 'legacy') not in ('legacy', 'matched'):
        raise ValueError('Unexpected Task 1 parent instance mode')
    if ((plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'])
            != ('m-owodb', 1, False, 0) or plan['arms'] != ARMS or len(plan['active_classes']) != 20
            or roadmap_id not in PARENT_BUDGETS
            or (roadmap_id == 'G1-4c' and plan.get('instance_mode') != 'matched')
            or (budget['epochs'], budget['batch'], budget['seed']) != (PARENT_BUDGETS[roadmap_id], 2, 42)
            or budget['steps_per_arm'] != budget['epochs'] * (plan['fit_images'] // budget['batch'])):
        raise ValueError('Unexpected M Task 1 parent training plan')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the shared repository root')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, screening_sha256=plan['screening']['sha256'],
                    extension_sha256=plan['extension_sha256'], torch_version=str(torch.__version__))
    preflight = output / 'preflight.json'
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        if cli.preflight:
            arms = {arm: preflight_arm(plan, arm, output) for arm in ARMS}
            if arms['control'] != arms['novelty_only']:
                raise ValueError('Paired full-20-class preflight inputs or initial weights differ')
            pin_json(preflight, dict(**identity, arms=arms))
            return

        pinned = read_json(preflight)
        if any(pinned.get(key) != value for key, value in identity.items()):
            raise ValueError('The parent recipe, data or source changed since CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        args = training_args(plan, cli.arm, output, 'cuda')
        args.g1_4a_identity = dict(**identity, arm=cli.arm)
        directory = Path(args.output_dir)
        checkpoint = directory / 'checkpoint.pth'
        if checkpoint.is_file():
            saved = load_local_checkpoint(checkpoint)
            if getattr(saved['args'], 'g1_4a_identity', None) != args.g1_4a_identity:
                raise ValueError('Checkpoint does not belong to the preflighted parent arm')
            del saved
            args.resume = str(checkpoint)
        completion = directory / 'training_complete.json'
        if not completion.exists():
            train_detector(args)
        if not checkpoint.is_file() or read_json(completion)['last_epoch'] != args.epochs - 1:
            raise ValueError('Task 1 parent did not reach the fixed terminal round')
        graph = output / cli.arm / 'gnn'
        endpoint = output / cli.arm / 'endpoint.json'
        if not endpoint.exists():
            torch.cuda.empty_cache()
            subprocess.run([sys.executable, '-B', '-u', str(source / 'tools/owod/calibrate_interference_gnn.py'),
                            *calibration_args(args, checkpoint, graph, 'cuda')], check=True)
            write_json(endpoint, dict(identity=args.g1_4a_identity, checkpoint_sha256=file_sha256(checkpoint),
                                      gnn_sha256=file_sha256(graph / 'gnn_stage0.pt'),
                                      calibration=file_sha256(graph / 'calibration_complete.json')))


if __name__ == '__main__':
    main()
