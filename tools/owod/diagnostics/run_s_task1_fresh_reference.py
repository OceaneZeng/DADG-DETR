"""Fit one masked S Task 1 native reference from the locked training-only cohorts."""

from argparse import ArgumentParser, Namespace
import math
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from datasets.coco import CocoDetection, make_coco_transforms
from engine import train_one_epoch
from models.graph_local.discovery import build, make_ema
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.gnn_calibration import atomic_torch_save, build_calibration_dataset, set_seed
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.screening_data import write_json
from util.misc import collate_fn


def optimizer_for(model, args):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = args.lr
        if any(key in name for key in args.lr_backbone_names):
            lr = args.lr_backbone
        elif any(key in name for key in args.lr_linear_proj_names):
            lr *= args.lr_linear_proj_mult
        elif 'class_embed' in name:
            lr *= args.class_embed_lr_mult
        groups.setdefault(lr, []).append(parameter)
    return torch.optim.AdamW([dict(params=parameters, lr=lr) for lr, parameters in groups.items()],
                             lr=args.lr, weight_decay=args.weight_decay)


def pin_json(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f'Existing run input changed: {path}')
    else:
        write_json(path, value)


def checked_cohort(record, root, cohort):
    path = verified(record)
    payload = read_json(path)
    ids = [row['id'] for row in payload['images']]
    sources = [row['owod_source_id'] for row in payload['images']]
    if ids != cohort['image_ids'] or sources != cohort['source_ids'] or len(ids) != record['images']:
        raise ValueError(f'Changed sealed image identity: {path}')
    for row, digest in zip(payload['images'], record['image_sha256'], strict=True):
        verified(dict(path=root / row['file_name'], sha256=digest))
    return path, payload


def get_inputs(plan, fold, output):
    inputs = plan['server_inputs']
    receipt = read_json(verified(inputs['materialization']))
    rosters = read_json(verified(inputs['rosters']))
    if receipt['state'] != 'complete' or receipt['plan_sha256'] != inputs['rosters']['sha256']:
        raise ValueError('The sealed server cohort audit is missing or incompatible')
    manifest_path = verified(rosters['inputs']['manifest'])
    manifest = read_json(manifest_path)
    if manifest['schema_version'] != 3 or manifest['protocol'] != 's-owodb':
        raise ValueError('Expected the verified S-OWODB author protocol')
    root = resolve_image_root(manifest_path.resolve(), manifest)
    roster = rosters['folds'][fold]
    visible = roster['visible']
    fit, payload = checked_cohort(receipt['folds'][f'{fold}/fit'], root, roster['fit'])
    if {row['category_id'] for row in payload['annotations']} != set(visible):
        raise ValueError('Fitting data must expose exactly the sealed visible categories')
    _, visible_eval = checked_cohort(receipt['folds'][f'{fold}/visible_holdout'], root, roster['visible_holdout'])
    _, proxy_eval = checked_cohort(receipt['folds'][f'{fold}/proxy_holdout'], root, roster['proxy_holdout'])
    holdout = dict(visible_eval)
    for key in ('images', 'annotations', 'categories'):
        holdout[key] = sorted(visible_eval[key] + proxy_eval[key], key=lambda row: row['id'])
    if any(len({row['id'] for row in holdout[key]}) != len(holdout[key])
           for key in ('images', 'annotations', 'categories')):
        raise ValueError('Repeated holdout record across visible and proxy roles')
    holdout_path = output / 'holdout.json'
    pin_json(holdout_path, holdout)
    evaluation = dict(manifest['evaluation'], test_split='sealed_s_task1_training_source', duplicate_test_entries=0,
                      image_source_ids=[row['owod_source_id'] for row in holdout['images']])
    args = Namespace(**read_json(verified(inputs['args'][fold])))
    schedule = plan['schedule']
    if (args.owod_protocol != 's-owodb' or args.owod_stage != 0 or args.owod_phase != 'increment'
            or args.owod_known_class_ids != visible or args.owod_current_class_ids != visible
            or args.owod_previous_class_ids or args.discovery_scoring != 'focal' or args.owod_max_detections != 50
            or args.discovery_warmup != 1 or args.discovery_pseudo_epoch_offset != 0
            or any(getattr(args, key) for key in ('pretrained', 'resume', 'frozen_weights', 'graph_gnn_checkpoint',
                                                'instance_cache'))):
        raise ValueError('The archived arguments do not bind the intended native class-masked initialization')
    args.train_ann, args.val_ann = str(fit), str(holdout_path)
    args.coco_path = args.owod_image_root = str(root)
    args.output_dir = str(output)
    args.owod_evaluation = evaluation
    args.owod_manifest = str(manifest_path.resolve())
    args.backbone_weights = str(verified(inputs['backbone']))
    args.epochs = schedule['epochs_per_fold']
    args.batch_size = schedule['batch_per_gpu']
    args.world_size, args.num_workers, args.distributed = 1, 0, False
    pin_json(output / 'args.json', vars(args))
    train_data = CocoDetection(root, fit, make_coco_transforms('train', lightweight=True), return_masks=False,
                               source_objects=True)
    evaluation_data = build_calibration_dataset(root, holdout_path, lightweight=True)
    if (train_data.ids != roster['fit']['image_ids'] or len(train_data) != schedule['fit_images_per_fold']
            or len(evaluation_data) != schedule['terminal_holdout_images_per_fold']):
        raise ValueError('Unexpected fit or evaluation budget')
    return args, train_data, evaluation_data


def fit(plan, identity, args, model, criterion, dataset, device, output, *, prefix=None, lr_scale=1.):
    optimizer = optimizer_for(model, args)
    ema = make_ema(model)
    start = prefix['rounds_done'] if prefix is not None else 0
    paths = {epoch: output / f'round-{epoch + 1:02d}.pt' for epoch in range(start, args.epochs)}
    complete = [epoch for epoch, path in paths.items() if path.is_file()]
    next_epoch = start + len(complete)
    if not paths or complete != list(range(start, next_epoch)):
        raise ValueError('Checkpoint sequence is incomplete')
    steps = len(dataset) // args.batch_size
    if steps * args.epochs != plan['schedule']['max_optimizer_steps_per_fold'] or len(dataset) % args.batch_size:
        raise ValueError('Changed admitted optimizer step budget')
    records = []
    if complete or prefix is not None:
        saved = (torch.load(paths[complete[-1]], map_location='cpu', weights_only=True, mmap=True)
                 if complete else prefix)
        if (not saved['diagnostic_only'] or (complete and saved['identity'] != identity)
                or saved['rounds_done'] != next_epoch
                or int(saved['ema']['ema_update_count']) != next_epoch * steps):
            raise ValueError('Checkpoint is incompatible with this locked run')
        model.load_state_dict(saved['model'], strict=True)
        ema.load_state_dict(saved['ema'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        records = list(saved['records'])
        del saved
        if not complete:
            for group in optimizer.param_groups:
                group['lr'] *= lr_scale
    for epoch in range(next_epoch, args.epochs):
        seed = args.seed + 100 * (epoch + 1)
        set_seed(seed)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn,
                            generator=torch.Generator().manual_seed(seed))
        write_json(output / 'status.json', dict(state='training', epoch=epoch, start_steps=epoch * steps))
        stats = train_one_epoch(model, criterion, loader, optimizer, device, epoch, args.clip_max_norm,
                                print_freq=100, discovery_teacher=ema)
        updates = int(ema.ema_update_count)
        if updates != (epoch + 1) * steps or not math.isfinite(stats['loss']):
            raise ValueError('Unexpected optimizer trajectory or nonfinite loss')
        seen = set(model.memory.counts[:model.memory.known_slots].nonzero().flatten().tolist())
        if not seen <= set(args.owod_known_class_ids):
            raise ValueError('Hidden category leaked into the known memory slots')
        records.append(dict(epoch=epoch, steps=updates, stats=stats))
        atomic_torch_save(dict(identity=identity, diagnostic_only=True, rounds_done=epoch + 1, records=records,
                               model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict()), paths[epoch])
        write_json(output / 'rounds.json', records)
    return paths[args.epochs - 1]


@torch.inference_mode()
def evaluate(model, post, data, args, device, output):
    model.eval()
    rows = {}
    loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
    write_json(output / 'status.json', dict(state='evaluating_terminal_fold'))
    for step, (samples, targets) in enumerate(loader, 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].view(1, 2).to(device)
        prediction = post(model(samples.to(device)), size)[0]
        rows[image_id] = {key: prediction[key].cpu() for key in ('boxes', 'labels', 'scores')}
        if step == 1 or step % 128 == 0:
            print(f'Terminal evaluation {step}/{len(data)} images', flush=True)
    known = args.owod_known_class_ids
    if set(rows) != set(data.ids):
        raise ValueError('Terminal evaluation is incomplete')
    atomic_torch_save(rows, output / 'predictions.pt')
    return evaluate_author_benchmark(rows, data.coco, known, [], known, args.owod_evaluation)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--fold', choices=('visible_even', 'visible_odd'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    if plan['protocol'] != 's-owodb' or plan['task'] != 1 or plan['formal']:
        raise ValueError('Expected a fixed S Task 1 diagnostic reference budget')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['server_inputs']['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the repository root')
    device = torch.device('cpu' if cli.preflight else 'cuda:0')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not visible.startswith('GPU-') or ',' in visible or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified idle RTX 3090 by UUID')
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if (cli.output / 'comparison.json').exists():
            raise FileExistsError(cli.output / 'comparison.json')
        args, train_data, data = get_inputs(plan, cli.fold, cli.output)
        set_seed(args.seed)
        model, criterion, posts = build(Namespace(**{**vars(args), 'device': str(device)}))
        known = args.owod_known_class_ids
        post = posts['bbox']
        if not model.known_ids == criterion.known_ids == criterion.base.active_class_ids == post.known_ids == known:
            raise ValueError('Model, criterion or readout class mask disagrees with the sealed fold')
        identity = dict(plan_sha256=cli.plan_sha256, fold=cli.fold, args_sha256=file_sha256(cli.output / 'args.json'),
                        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
        if cli.preflight:
            print('Verified model build and both input cohorts', cli.fold, flush=True)
            write_json(cli.output / 'preflight.json', dict(**identity, fit=len(train_data), holdout=len(data)))
            return
        checkpoint = fit(plan, identity, args, model.to(device), criterion.to(device), train_data, device, cli.output)
        metrics = evaluate(model, post, data, args, device, cli.output)
        success = metrics['known_ap50'] >= 0.10 and metrics['u_recall'] > 0
        write_json(cli.output / 'comparison.json', dict(**identity, state='complete', formal=False, passed=success,
                   checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint), metrics=metrics))
        write_json(cli.output / 'status.json', dict(state='complete', passed=success))


if __name__ == '__main__':
    main()
