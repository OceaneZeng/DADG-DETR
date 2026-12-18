"""Diagnose native encoder quality ranking using the frozen M Task 2 fit cohorts."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from statistics import mean, median

from filelock import FileLock
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.analysis.m_task2_size_frozen_readout import summarize, trace_panel
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import ordinary
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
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


def cutoff_reference(cli, plan):
    scope = checked(cli.cutoff_plan, cli.cutoff_plan_sha256)
    archive = checked(**scope['fit_calibration_result'])
    if ((scope['protocol'], scope['task'], scope['formal']) != ('m-owodb', 2, False)
            or scope['fit_calibration_plan']['sha256'] != cli.plan_sha256
            or any(scope[key] != plan[key] for key in ('checkpoint', 'fit_seal', 'scoring_plan', 'training_receipt', 'budget'))
            or archive['plan_sha256'] != cli.plan_sha256 or archive['state'] != 'complete'
            or archive['detector_checkpoint_sha256'] != plan['checkpoint']['sha256']
            or not archive['fit_exposed'] or archive['decisions'] != ['global_competition']):
        raise ValueError('Changed fit-only cutoff attribution scope')
    return archive['panels']


def cutoff_summary(sizes, rows, support, reference):
    archived = checked(reference['path'], reference['sha256'])
    if archived['size_trace'] != sizes or archived['targets'].keys() != {str(key) for key in rows}:
        raise ValueError('Changed frozen size trace or target identities')
    for key, row in rows.items():
        if any(row[field] != archived['targets'][str(key)][field]
               for field in ('image_id', 'category', 'size', 'decoder_hits')):
            raise ValueError(f'Changed frozen target identity or decoder coverage: {key}')
    previous = {int(key): value for key, value in archived['quality_support'].items()}
    if support.keys() != previous.keys():
        raise ValueError('Changed archived dense-without-shortlist targets')
    groups = ('all', 'has_lower_iou_neighbor', 'no_lower_iou_neighbor')
    counts, totals = {group: Counter() for group in groups}, {group: Counter() for group in groups}
    for key, row in support.items():
        old = previous[key]
        if any(row[field] != old[field] for field in (
                'eligible_cells', 'native_nearby_eligible_cells', 'native_cutoff_rank', 'best_rank', 'within_double_cutoff')):
            raise ValueError(f'Changed frozen cutoff rank or eligibility: {key}')
        if 'calibration' not in old:
            continue
        current = row['calibration']
        if any(current[field] != old['calibration'][field] for field in (
                'inversion', 'low_iou_neighbors', 'ranked_supported_cell',
                'rank_among_supervised_neighbors', 'outside_neighbors_ranked_ahead')):
            raise ValueError(f'Changed archived rank for the supervised target: {key}')
        composition = row['cutoff_composition']
        stratum = 'has_lower_iou_neighbor' if current['low_iou_neighbors'] else 'no_lower_iou_neighbor'
        for group in ('all', stratum):
            totals[group].update(primary_targets=1, outranking_cells=composition['outranking_cells'],
                                 tied_cells=composition['tied_cells'])
            for item in composition['counts']:
                dimensions = tuple(item[field] for field in ('level', 'target_overlap', 'other_current_overlap', 'neighborhood'))
                counts[group][dimensions] += item['cells']
    if totals['all']['primary_targets'] != archived['calibration']['primary_targets']:
        raise ValueError('Changed registered quality cutoff primary group')
    return {group: dict(**totals[group], counts=[
        dict(level=level, target_overlap=target, other_current_overlap=other, neighborhood=neighborhood, cells=count)
        for (level, target, other, neighborhood), count in sorted(counts[group].items())
    ]) for group in groups}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoff-plan', type=Path)
    parser.add_argument('--cutoff-plan-sha256')
    cli = parser.parse_args()
    if bool(cli.cutoff_plan) != bool(cli.cutoff_plan_sha256):
        parser.error('Cutoff attribution requires its registered plan and digest')
    plan = checked(cli.plan, cli.plan_sha256)
    cutoff = cutoff_reference(cli, plan) if cli.cutoff_plan else None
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
            rows, count = trace_panel(model, fold['path'], root, current, device, support,
                                      calibration=True, composition=cutoff is not None)
            sizes = summarize(rows)
            if (rows.keys() != {ann['id'] for ann in panel['annotations'] if ordinary(ann)}
                    or sizes['medium_or_large']['targets'] != fold['ordinary_medium_large_targets']):
                raise ValueError(f'Changed fit panel targets: {tag}')
            total = calibration_summary(support)
            report = cli.output / f'{tag}.json'
            details = dict(calibration=total)
            if cutoff is not None:
                details['cutoff_composition'] = cutoff_summary(sizes, rows, support, cutoff[tag])
            write_json(report, dict(size_trace=sizes, targets=rows, quality_support=support, **details))
            reports[tag] = dict(path=str(report), sha256=file_sha256(report), **details)
            forwards += count
        if forwards != budget['maximum_model_forwards']:
            raise ValueError('Unexpected fit-only forward count')
        if cutoff is not None:
            write_json(destination, dict(state='complete', formal=False, fit_exposed=True, optimizer_updates=0,
                                         plan_sha256=cli.cutoff_plan_sha256, calibration_plan_sha256=cli.plan_sha256,
                                         detector_checkpoint_sha256=checkpoint['sha256'], detector_forwards=forwards,
                                         archived_ranks_reproduced=True, panels=reports))
            return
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
