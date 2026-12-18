"""G1-6-4 M Task 1. Screen coverage ranking against the sealed ten-epoch G1-6-2 control."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from main import load_local_checkpoint, main as train_detector
from models.graph_local.discovery import DiscoveryPostProcess, build_discovery_postprocessor
from models.graph_local.instance_proposals import COVERAGE_RANK_MARGIN, COVERAGE_RANK_WEIGHT
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.run_m_task1_clean_parent import preflight_arm, training_args
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import preflight_panels, smoke
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run
from tools.owod.diagnostics.trace_m_task1_layer_coverage import summarize, trace_image
from tools.owod.diagnostics.trace_m_task1_unknown_misses import sealed_panels
from util.misc import collate_fn


def candidate_args(plan, output, device):
    args = training_args(plan, 'control', output, device)
    args.output_dir = str(output / 'coverage' / 'increment')
    args.g1_6_bank = False
    args.screen_coverage_rank = True
    args.screen_detach_rank_features = True
    return args


def preflight(plan, output, identity, *, args=None):
    if args is None:
        args = candidate_args(plan, output, 'cpu')
    screening = preflight_arm(plan, 'control', output, args=args)
    panels = preflight_panels(plan, output, screening)
    previous = read_json(verified(plan['previous_preflight']['receipt']))
    control = read_json(verified(plan['control']['config']))
    fields = ('owod_protocol', 'owod_stage', 'owod_phase', 'owod_recipe', 'owod_screening', 'owod_manifest',
              'train_ann', 'val_ann', 'owod_known_class_ids', 'owod_evaluation', 'owod_max_detections',
              'activation_checkpointing', 'backbone_weights', 'instance_mode', 'num_queries', 'lightweight',
              'discovery_version', 'discovery_scoring', 'discovery_ambiguous_objectness_weight',
              'discovery_duplicate_novelty_iou', 'discovery_warmup', 'g1_6_bank', 'lr', 'lr_backbone',
              'epochs', 'lr_drop', 'eval_interval', 'batch_size', 'seed', 'num_workers', 'pretrained', 'resume')
    changed = [key for key in fields if control[key] != getattr(args, key)]
    if changed:
        raise ValueError(f'Unmatched G1-6-2 settings: {changed}')
    if (previous['torch_version'] != identity['torch_version']
            or control['g1_6_identity'] != dict(previous, arm='control')
            or screening['fit_sha256'] != plan['fit']['sha256']
            or screening['holdout_sha256'] != plan['known_holdout']['sha256']
            or args.owod_max_detections != 50 or args.num_queries != 100):
        raise ValueError('Changed control identity, images or inference budget')
    payload = load_local_checkpoint(verified(plan['control']))
    if (payload['epoch'] != 9 or payload['args'].g1_6_identity != control['g1_6_identity']
            or payload['args'].g1_6_bank or 'pseudo_bank' in payload):
        raise ValueError('Expected the archived, bank-free round-ten control')
    return dict(**identity, screening=screening, panels=panels, control_sha256=plan['control']['sha256'])


@torch.inference_mode()
def score_split(model, args, label, record, directory):
    known = args.owod_known_class_ids
    dataset = build_calibration_dataset(Path(args.owod_image_root), verified(record), args.lightweight)
    # Match the original native known-only evaluation and the representative-refill proxy evaluation.
    proxy = label != 'known_holdout'
    post = (DiscoveryPostProcess(known_ids=known, max_detections=50, scoring='focal', representative_refill=True)
            if proxy else build_discovery_postprocessor(args))
    spec = args.owod_evaluation
    if proxy:
        spec = dict(spec, known_only_screening=False, test_split=label, duplicate_test_entries=0,
                    image_source_ids=[dataset.coco.imgs[i]['owod_source_id'] for i in dataset.ids])
    predictions, rows = {}, {}
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    for step, (samples, targets) in enumerate(loader, 1):
        sizes = torch.stack([target['orig_size'] for target in targets]).cuda()
        values = model(samples.to('cuda'))
        for index, (target, result) in enumerate(zip(targets, post(values, sizes), strict=True)):
            image = int(target['image_id'])
            predictions[image] = {key: result[key].cpu() for key in ('scores', 'labels', 'boxes')}
            if proxy:
                trace_image(values, sizes[index], image, dataset.coco.imgToAnns.get(image, []), known, rows,
                            batch_index=index)
        if step == 1 or step % 128 == 0 or step == len(loader):
            print(f'{directory.name} {label}: Inference {step}/{len(loader)} batches', flush=True)
    metrics = evaluate_author_benchmark(predictions, dataset.coco, known, [], known, spec)
    if proxy:
        if not rows or len(rows) != metrics['unknown_gt']:
            raise ValueError('Trace and proxy unknown counts differ')
        metrics['coverage'] = summarize(rows.values())
        write_json(directory / f'{label}-coverage.json', rows)
    return metrics


def evaluate(plan, output, receipt, arm, checkpoint):
    directory = output / arm
    path = directory / 'endpoint.json'
    identity = dict(plan_sha256=receipt['plan_sha256'], checkpoint_sha256=file_sha256(checkpoint), arm=arm)
    if path.is_file():
        report = read_json(path)
        if report['identity'] != identity:
            raise ValueError('Endpoint does not match this plan and checkpoint')
        return report
    args = training_args(plan, 'control', output, 'cuda')
    configure_run(args)
    model, _ = load_detector(args, checkpoint, torch.device('cuda'))
    model.eval()
    selector = model.detr.transformer.instance_proposals
    if selector.rank_within_level or selector.match_encoder_counts or selector.shortlist_multiplier != 12:
        raise ValueError('Changed native selection policy')
    known = score_split(model, args, 'known_holdout', plan['known_holdout'], directory)
    panels = {key: score_split(model, args, key, panel, directory) for key, panel in receipt['panels'].items()}
    report = dict(identity=identity, batch_size=args.batch_size, known_ap50=known['known_ap50'], panels=panels)
    if arm == 'control':
        archived = read_json(verified(plan['control_endpoint']))
        if (archived['identity']['checkpoint_sha256'] != identity['checkpoint_sha256']
                or any(panels[k]['unknown_gt'] != archived['panels'][k]['unknown_gt'] for k in panels)):
            raise ValueError('Archived endpoint does not cover this checkpoint and proxy GT')
        report['replay_delta'] = dict(known_ap50=report['known_ap50'] - archived['known_ap50'],
                                      u_recall={k: panels[k]['u_recall'] - archived['panels'][k]['u_recall']
                                                for k in panels})
    write_json(path, report)
    print(f"{arm} known AP50 {report['known_ap50']:.6f}, proxy U-Recall {panels['holdout1024']['u_recall']:.6f}",
          flush=True)
    return report

def train(plan, output, receipt, *, args=None):
    if args is None:
        args = candidate_args(plan, output, 'cuda')
    args.g1_6_4_identity = {key: receipt[key] for key in ('commit', 'plan_sha256', 'torch_version', 'screening')}
    directory = Path(args.output_dir)
    checkpoint = directory / 'checkpoint.pth'
    complete = directory / 'training_complete.json'
    if checkpoint.is_file():
        previous = load_local_checkpoint(checkpoint)
        if getattr(previous['args'], 'g1_6_4_identity', None) != args.g1_6_4_identity:
            raise ValueError('Candidate checkpoint identity changed')
        del previous
        args.resume = str(checkpoint)
    if not complete.is_file():
        print(f"{plan['roadmap_id']} training {directory.parent.name}, bank disabled", flush=True)
        train_detector(args)
    if read_json(complete)['last_epoch'] != 9 or not checkpoint.is_file():
        raise ValueError('Candidate did not complete round ten')
    with (directory / 'metrics.jsonl').open() as stream:
        metrics = [json.loads(line) for line in stream]
    if [m['epoch'] for m in metrics] != list(range(10)):
        raise ValueError('Incomplete training metrics')
    report = dict(known_ap50=metrics[-1]['test_owod_known_ap50'],
                  rank_active_by_epoch=[m['train_coverage_rank_active_unscaled'] for m in metrics],
                  rank_loss_by_epoch=[m['train_loss_coverage_rank'] for m in metrics])
    if getattr(args, 'screen_unknown_rank', False):
        for field in ('unknown_rank_active_unscaled', 'unknown_rank_targets_unscaled', 'loss_unknown_rank'):
            report[field + '_by_epoch'] = [m['train_' + field] for m in metrics]
    if getattr(args, 'screen_matched_rank', False):
        for field in ('matched_rank_active_unscaled', 'matched_rank_targets_unscaled', 'loss_matched_rank'):
            report[field + '_by_epoch'] = [m['train_' + field] for m in metrics]
    if getattr(args, 'screen_level_alignment', False):
        for field in ('level_alignment_supported_unscaled', 'level_alignment_active_unscaled', 'loss_level_alignment'):
            report[field + '_by_epoch'] = [m['train_' + field] for m in metrics]
    return checkpoint, report


def compare(control, candidate, gates):
    base, ranked = (arm['panels']['holdout1024'] for arm in (control, candidate))
    if ranked['unknown_gt'] != base['unknown_gt']:
        raise ValueError('Coverage denominators differ')
    final_gain = ranked['coverage']['all']['covered']['final'] - base['coverage']['all']['covered']['final']
    deltas = dict(known_ap50_pp=100 * (candidate['known_ap50'] - control['known_ap50']),
                  holdout1024_u_recall_pp=100 * (ranked['u_recall'] - base['u_recall']),
                  reference128_u_recall_pp=100 * (candidate['panels']['reference128']['u_recall']
                                                  - control['panels']['reference128']['u_recall']),
                  unknown_predictions_ratio=ranked['unknown_predictions'] / base['unknown_predictions'],
                  final_covered=final_gain)
    checks = dict(proxy_gain=deltas['holdout1024_u_recall_pp'] >= gates['holdout1024_u_recall_delta_pp_min'],
                  reference=deltas['reference128_u_recall_pp'] >= gates['reference128_u_recall_delta_pp_min'],
                  known_ap=deltas['known_ap50_pp'] >= gates['known_ap50_delta_pp_min'],
                  unknown_count=deltas['unknown_predictions_ratio'] <= gates['unknown_predictions_ratio_max'],
                  final_coverage=deltas['final_covered'] > 0)
    return dict(checks=checks, passed=all(checks.values()), deltas=deltas)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (plan['commit'] != commit or plan['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or file_sha256(Path(MSDA.__file__)) != plan['extension_sha256']):
        raise ValueError('Changed source, device or MSDA extension')
    if ((plan['roadmap_id'], plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'],
         plan['instance_mode']) != ('G1-6-4', 'm-owodb', 1, False, 0, 'matched')
            or plan['budget'] != dict(batch=2, epochs=10, seed=42, steps_per_arm=74480)
            or plan['coverage_rank']['weight'] != COVERAGE_RANK_WEIGHT
            or plan['coverage_rank']['margin'] != COVERAGE_RANK_MARGIN
            or not plan['gates']['holdout1024_final_coverage_must_improve']
            or plan['panel_seal'] != plan['previous_preflight']['receipt']):
        raise ValueError('Changed G1-6-4 screening contract')
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / 'preflight.json'
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, torch_version=str(torch.__version__))
    with FileLock(str(output / 'screen.lock'), timeout=0):
        if cli.preflight:
            pin_json(receipt_path, preflight(plan, output, identity))
            print('Matched control configuration, initialization, seals and checkpoint verified', flush=True)
            return
        receipt = read_json(receipt_path)
        panels, _ = sealed_panels(plan, read_json(verified(plan['manifest'])))
        if any(receipt[k] != v for k, v in identity.items()) or panels != receipt['panels']:
            raise ValueError('Receipt and sealed inputs differ')
        smoke()
        control = evaluate(plan, output, receipt, 'control', verified(plan['control']))
        checkpoint, training = train(plan, output, receipt)
        candidate = evaluate(plan, output, receipt, 'coverage', checkpoint)
        result = compare(control, candidate, plan['gates'])
        write_json(output / 'comparison.json', dict(
            **identity, run_id=plan['run_id'], protocol='m-owodb', task=1, formal=False, author_test_evaluations=0,
            gpu_uuid=plan['gpu_uuid'], arm_endpoint_round=10, late_decay_evaluated=False, training=training,
            control=control, coverage=candidate, **result))
        print(f"G1-6-4 fixed endpoint: {result}", flush=True)


if __name__ == '__main__':
    main()
