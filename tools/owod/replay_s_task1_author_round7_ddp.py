"""Check S Task 1 round-seven native parity through the original DDP evaluation path."""

from argparse import ArgumentParser
import os
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock
from pycocotools.coco import COCO
import torch
import torch.distributed as dist

from main import get_args_parser, main as evaluate
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.probe_formal_top50_coverage import verified
from tools.owod.reevaluate_m_task1_locked_unknown import OUTPUT_FIELDS, PREDICTION_FIELDS
from tools.owod.replay_s_task1_mixed_locked_unknown import compare, select_native_representative_refill
from tools.owod.run_s_task1_fresh_reference import atomic_torch_save
from tools.owod.screening_data import write_json


def evaluate_rank(plan, options, rank, world_size):
    manifest_path = verified(plan['manifest']).resolve()
    manifest = checked(**plan['manifest'])
    visible = manifest['stages'][0]['classes']
    annotation = verified(plan['annotation']).resolve()
    checkpoint = verified(plan['checkpoint']).resolve()
    settings = checked(**plan['config'])
    evaluation = manifest['evaluation']
    if ((manifest['protocol'], manifest['schema_version'], evaluation['test_split'], evaluation['ap_mode'])
            != ('s-owodb', 3, 'test', 'voc2007_11point')
            or settings['owod_evaluation'] != evaluation or settings['owod_known_class_ids'] != visible
            or Path(settings['val_ann']).resolve() != annotation
            or (settings['world_size'], settings['batch_size'], settings['num_workers']) != (world_size, 2, 4)):
        raise ValueError('Changed frozen round-seven S Task 1 configuration')
    args = get_args_parser().parse_args([*plan['original_evaluation_arguments'], '--eval', '--resume', str(checkpoint),
                                       '--output_dir', str(options.output / 'official')])
    if (Path(args.owod_manifest).resolve() != manifest_path or not args.owod_discovery
            or (args.owod_stage, args.owod_phase, args.discovery_scoring, args.batch_size, args.num_workers)
            != (0, 'increment', 'focal', 2, 4)):
        raise ValueError('Changed original author evaluation arguments')
    rows = []

    def observe(post, outputs, sizes, targets, results, *, samples):
        for i, (size, target, canonical) in enumerate(zip(sizes, targets, results, strict=True)):
            values = {key: outputs[key][i:i+1] for key in OUTPUT_FIELDS}
            native, candidate, selection = select_native_representative_refill(post, values, size, visible, canonical)
            known = native['labels'] != 91
            if (not torch.equal(native['labels'], candidate['labels'])
                    or any(not torch.equal(native[key][known], candidate[key][known]) for key in PREDICTION_FIELDS)):
                raise ValueError('Changed native known rows or per-image unknown quota')
            rows.append((int(target['image_id']), native, candidate, selection))

    metrics = evaluate(args, bbox_observer=observe)
    expected = plan['native_round7_metrics']
    fresh = {key: metrics[f'owod_{key}'] for key in expected}
    if rank == 0:
        write_json(options.output / 'native-parity.json', dict(passed=fresh == expected, actual=fresh, expected=expected))
    if fresh != expected:
        raise ValueError('The original DDP evaluation path disagrees with archived round-seven native metrics')

    shards = [None] * world_size if rank == 0 else None
    dist.gather_object(rows, shards, dst=0)
    if rank != 0:
        return
    predictions, selections = dict(native={}, candidate={}), {}
    for rows in shards:
        if len(rows) != plan['model_forwards'] // world_size:
            raise ValueError('Changed author sampler partition size')
        for image, native, candidate, selection in rows:
            if image in selections:
                raise ValueError('Repeated author image')
            predictions['native'][image], predictions['candidate'][image] = native, candidate
            selections[image] = selection
    dataset = SimpleNamespace(coco=COCO(str(annotation)))
    direct = evaluate_author_benchmark(predictions['native'], dataset.coco, visible, [], visible, evaluation)
    if direct != fresh:
        raise ValueError('Captured native predictions disagree with official evaluation')
    report = compare(predictions, dataset, visible, evaluation, selections, plan['gate'])
    atomic_torch_save(predictions, options.output / 'predictions.pt')
    write_json(options.output / 'comparison.json', dict(state='complete', formal=False, optimizer_updates=0,
               protocol='s-owodb', task=1, checkpoint_epoch=plan['checkpoint_epoch'], model_forwards=len(selections),
               plan_sha256=options.plan_sha256, selection_rule=plan['selection_rule'], **report))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    plan = checked(options.plan, options.plan_sha256)
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if (world != 2 or not 0 <= rank < world or int(os.environ['LOCAL_RANK']) != rank
            or torch.cuda.device_count() != world or any(torch.cuda.get_device_name(i) != 'NVIDIA GeForce RTX 3090'
                                                        for i in range(world))
            or os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['gpu_uuids']):
        raise ValueError('Use two admitted RTX 3090 UUIDs in the registered rank order')
    if (plan['scope'], plan['formal'], plan['selection_rule'], plan['model_forwards'], plan['optimizer_updates']) != (
            'frozen_author_round7_ddp', False, 'native_representative_refill', 4952, 0):
        raise ValueError('Expected the fixed S Task 1 round-seven read-only replay')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the pinned sm_86 extension at the repository root')
    options.output.mkdir(parents=True, exist_ok=True)
    try:
        if rank == 0:
            with FileLock(str(options.output / 'run.lock'), timeout=0):
                if any((options.output / name).exists() for name in ('native-parity.json', 'comparison.json')):
                    raise FileExistsError('Author endpoint already evaluated in this output')
                evaluate_rank(plan, options, rank, world)
        else:
            evaluate_rank(plan, options, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
