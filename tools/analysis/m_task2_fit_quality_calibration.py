"""Diagnose native encoder quality ranking using the frozen M Task 2 fit cohorts."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import mean, median

from filelock import FileLock
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.analysis.m_task2_size_frozen_readout import summarize, trace_panel
from tools.owod.gnn_calibration import load_detector
from tools.owod.prepare_m_task2_score_holdout import ordinary
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def calibration_summary(support):
    view = [row['calibration'] for row in support.values() if 'calibration' in row]
    cells = [cell for row in view for cell in row['cells']]
    reliability = []
    for n in range(5):
        lower, upper = n / 5, (n + 1) / 5
        matched = [cell for cell in cells if lower <= cell['continuous_iou']
                   and (cell['continuous_iou'] < upper or n == 4)]
        reliability.append(dict(lower=lower, upper=upper, cells=len(matched),
                                mean_quality=mean(cell['quality_probability'] for cell in matched) if matched else None,
                                mean_iou=mean(cell['continuous_iou'] for cell in matched) if matched else None))
    local = sum(row['inversion'] for row in view)
    return dict(
        primary_targets=len(view), local_inversion=local, no_local_inversion=len(view) - local,
        without_low_iou_supervised_neighbor=sum(not row['low_iou_neighbors'] for row in view),
        median_native_rank=median(row['ranked_supported_cell'] for row in view) if view else None,
        median_neighbor_only_rank=median(row['rank_among_supervised_neighbors'] for row in view) if view else None,
        median_outside_neighbors_ahead=median(row['outside_neighbors_ranked_ahead'] for row in view) if view else None,
        calibration_by_target_iou=reliability,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    plan = checked(cli.plan, cli.plan_sha256)
    scoring = checked(**plan['scoring_plan'])
    trained = checked(**plan['training_receipt'])
    sealed = checked(**plan['fit_seal'])
    budget, gate = plan['budget'], plan['gate']
    if ((plan['protocol'], plan['task'], plan['formal'], budget['optimizer_updates'],
         budget['effective_batch'], budget['rtx3090_count']) != ('m-owodb', 2, False, 0, 1, 1)
            or trained['plan_sha256'] != plan['scoring_plan']['sha256']
            or trained['endpoints']['increment'] != plan['checkpoint'] or trained['formal']
            or sealed['state'] != 'complete' or not sealed['source_and_byte_disjoint'] or not sealed['fit_exposed']
            or sealed['plan_sha256'] != plan['fit_seal_plan']['sha256']
            or sealed['fit_sha256'] != scoring['fit_inputs']['increment']['sha256']
            or set(sealed['panels']) != {'fit-a', 'fit-b'}):
        raise ValueError('Changed registered fit cohort or control')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != trained['extension_sha256']:
        raise ValueError('Use the registered CUDA extension')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not gpu.startswith('GPU-') or ',' in gpu or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use one verified idle RTX 3090 by UUID')
    manifest_ref = scoring['data_manifest']
    manifest = checked(**manifest_ref)
    if (manifest['schema_version'], manifest['protocol'], manifest['evaluation']['ap_mode'],
            manifest['evaluation']['iou_threshold']) != (3, 'm-owodb', 'integral', .50):
        raise ValueError('Changed M author protocol binding')
    root = resolve_image_root(Path(manifest_ref['path']).resolve(), manifest)
    current = set(manifest['stages'][1]['classes'])
    checkpoint = plan['checkpoint']
    weight = Path(checkpoint['checkpoint'])
    if checkpoint['epoch'] != 5 or file_sha256(weight) != checkpoint['sha256']:
        raise ValueError('Changed frozen increment endpoint')
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        destination = cli.output / 'comparison.json'
        if destination.exists():
            raise FileExistsError(destination)
        device = torch.device('cuda:0')
        model, _ = load_detector(None, weight, device)
        model.eval()
        if model.detr.transformer.decoder.num_layers != 6:
            raise ValueError('Changed decoder depth')
        reports, forwards = {}, 0
        for tag, fold in sealed['panels'].items():
            panel = checked(fold['path'], fold['sha256'])
            refs = fold['sources_and_fingerprints']
            if (len(panel['images']) != fold['images']
                    or {image['owod_source_id'] for image in panel['images']} != refs.keys()
                    or {ann['category_id'] for ann in panel['annotations']} - current
                    or any(file_sha256(root / image['file_name']) != refs[image['owod_source_id']]
                           for image in panel['images'])):
                raise ValueError(f'Changed fit panel: {tag}')
            support = {}
            rows, count = trace_panel(model, fold['path'], root, current, device, support, calibration=True)
            sizes = summarize(rows)
            if (rows.keys() != {ann['id'] for ann in panel['annotations'] if ordinary(ann)}
                    or sizes['medium_or_large']['targets'] != fold['ordinary_medium_large_targets']):
                raise ValueError(f'Changed fit panel targets: {tag}')
            total = calibration_summary(support)
            report = cli.output / f'{tag}.json'
            write_json(report, dict(size_trace=sizes, targets=rows, quality_support=support, calibration=total))
            reports[tag] = dict(path=str(report), sha256=file_sha256(report), calibration=total)
            forwards += count
        if forwards != budget['maximum_model_forwards']:
            raise ValueError('Unexpected fit-only forward count')
        totals = [row['calibration'] for row in reports.values()]
        decisions = [name for name, field, threshold in (
            ('local_inversion', 'local_inversion', gate['minimum_inversion_share_for_local_priority']),
            ('global_competition', 'no_local_inversion', gate['minimum_non_inversion_share_for_global_priority']),
        ) if all(row['primary_targets'] >= gate['minimum_primary_targets_per_cohort']
                 and row[field] >= row['primary_targets'] * threshold for row in totals)]
        write_json(destination, dict(state='complete', formal=False, fit_exposed=True, plan_sha256=cli.plan_sha256,
                                     detector_checkpoint_sha256=checkpoint['sha256'], optimizer_updates=0,
                                     detector_forwards=forwards, panels=reports, decisions=decisions))


if __name__ == '__main__':
    main()
