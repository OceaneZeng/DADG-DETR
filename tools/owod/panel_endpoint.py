"""Record fixed training-source endpoints from a completed 10+3 phase."""
import argparse
import json
import math
from pathlib import Path

from tools.owod.protocol import file_sha256, read_json
from tools.owod.training_panels import SCOPE, panel_files, write_once


def proxy_metrics(checkpoint, args, path, label):
    import torch
    from torch.utils.data import DataLoader
    from models.deformable_detr import PostProcess
    from models.graph_local.discovery import build_discovery_postprocessor
    from models.owod_benchmark_eval import evaluate_author_benchmark
    from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
    from util.misc import collate_fn

    device = torch.device('cuda:0')
    detector, _ = load_detector(args, checkpoint, device)
    detector.eval()
    if args.owod_discovery:
        post = build_discovery_postprocessor(args)
    else:
        post = PostProcess(known_ids=args.owod_known_class_ids, max_detections=args.owod_max_detections,
                           unknown_threshold=args.unknown_threshold, include_unknown=False)
    data = build_calibration_dataset(Path(args.owod_image_root), path)
    order = [data.coco.imgs[i]['owod_source_id'] for i in data.ids]
    if len(order) != (128 if label == 'reference' else 1024) or len(order) != len(set(order)):
        raise ValueError('Unexpected proxy membership')
    spec = dict(args.owod_evaluation, known_only_screening=False, test_split='training_source_' + label,
                image_source_ids=order, duplicate_test_entries=0)
    predictions = {}
    with torch.inference_mode():
        for samples, targets in DataLoader(data, batch_size=2, collate_fn=collate_fn, num_workers=2):
            sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
            results = post(detector(samples.to(device)), sizes)
            for target, result in zip(targets, results, strict=True):
                predictions[int(target['image_id'])] = {k: result[k].cpu() for k in ('boxes', 'scores', 'labels')}
            if len(predictions) % 256 == 0:
                print(f'{label}: {len(predictions)}/{len(data)}', flush=True)
    if len(predictions) != len(order):
        raise ValueError('Incomplete proxy predictions')
    values = evaluate_author_benchmark(predictions, data.coco, args.owod_known_class_ids,
                                       args.owod_previous_class_ids, args.owod_current_class_ids, spec,
                                       include_wi_sources=True)
    fields = ['u_recall', 'unknown_precision', 'unknown_predictions', 'unknown_gt', 'a_ose', 'wi']
    if not all(math.isfinite(values[k]) for k in fields) or values['unknown_gt'] <= 0:
        raise ValueError('Invalid future-source proxy metrics')
    # No known positives are expected. Preserve the raw WI prefixes and achieved recall.
    return dict(images=len(order), annotation_sha256=file_sha256(path),
                wi_prefixes=values['wi_sources'], wi_target_recall=spec['wi_recall'],
                wi_scope='proxy prefixes only, no author WI claim', **{k: values[k] for k in fields})


def record(directory, token, protocol, stage, phase):
    from main import load_local_checkpoint
    checkpoint = directory / 'checkpoint.pth'
    digest = file_sha256(checkpoint)
    out = directory / 'endpoint.json'
    if out.exists():
        old = read_json(out)
        if (old['checkpoint_sha256'] != digest or old['panel_sha256'] != token[1]
                or (old['protocol'], old['stage'], old['phase']) != (protocol, stage, phase)):
            raise ValueError('Endpoint identity changed')
        return old
    marker = read_json(directory / 'training_complete.json')
    state = load_local_checkpoint(checkpoint)
    args = state['args']
    epoch = 9 if phase == 'increment' else 2
    if (state['epoch'] != epoch or marker['last_epoch'] != epoch or args.epochs != epoch + 1
            or (args.owod_protocol, args.owod_stage, args.owod_phase) != (protocol, stage, phase)
            or args.training_panels != token or args.owod_screening_sha256 != token[1]
            or not args.owod_evaluation['known_only_screening'] or args.paper_comparable_protocol):
        raise ValueError('Checkpoint is not the expected panel endpoint')
    del state
    _, files = panel_files(Path(args.owod_manifest), token, stage)
    if (Path(args.val_ann) != files['known']
            or Path(args.train_ann) != files['increment_train' if phase == 'increment' else 'train']):
        raise ValueError('Endpoint used a different split')
    rows = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()]
    if [r['epoch'] for r in rows] != list(range(epoch + 1)):
        raise ValueError('Training metrics are not contiguous')
    keys = ['current_ap50', 'known_ap50'] + (['previous_ap50'] if stage else [])
    metrics = {key: rows[-1]['test_owod_' + key] for key in keys}
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError('Missing or invalid known-panel metrics')
    final = stage == 0 or phase == 'finetune'
    report = dict(**SCOPE, protocol=protocol, task=stage+1, stage=stage, phase=phase, epoch=epoch,
                  task_endpoint=final, checkpoint_sha256=digest, panel_sha256=token[1],
                  known_images=len(args.owod_evaluation['image_source_ids']), known=metrics,
                  known_sha256=file_sha256(files['known']), unknown=None)
    if final and stage < 3:
        report['unknown'] = proxy_metrics(checkpoint, args, files['proxy'], 'proxy')
        if 'reference' in files:
            report['reference128'] = proxy_metrics(checkpoint, args, files['reference'], 'reference')
        k, u = metrics['known_ap50'], report['unknown']['u_recall']
        report['cross_panel_h_score'] = 2*k*u/(k+u) if k+u else 0.
    write_once(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--training-panels', nargs=2, required=True)
    parser.add_argument('--stage', type=int, choices=range(4), required=True)
    parser.add_argument('--phase', choices=('increment', 'finetune'), required=True)
    parser.add_argument('--protocol', choices=('m-owodb', 's-owodb'), required=True)
    args = parser.parse_args()
    result = record(args.directory, args.training_panels, args.protocol, args.stage, args.phase)
    print('Verified internal endpoint', result['task'], result['phase'], result['known'],
          (result.get('unknown') or {}).get('u_recall'), flush=True)


if __name__ == '__main__':
    main()
