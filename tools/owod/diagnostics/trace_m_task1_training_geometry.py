"""Trace native M Task 1 proposal stages on two sealed training-source panels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, arm_inputs
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_m_task1_author_geometry import GAPS, trace
from util.misc import collate_fn


def read_panel(fold, spec, seal, root, source_bytes, visible):
    path = verified(spec['panel'])
    annotations = read_json(path)
    images = annotations['images']
    observed = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images}
    if (observed != seal['source_bytes'] or len(observed) != spec['images']
            or len(images) != spec['images'] or seal['annotation']['sha256'] != spec['panel']['sha256']
            or seal['unrelated_fit_exposed_images'] != spec['unrelated_fit_exposed_images']):
        raise ValueError(f'Changed participant-isolated panel on {fold}')
    aliases = {alias(source) for source in observed}
    byte_ids = set(observed.values())
    if (len(aliases) != len(observed) or aliases & source_bytes.keys()
            or len(byte_ids) != len(observed) or not byte_ids.isdisjoint(source_bytes.values())):
        raise ValueError(f'Image identity or byte overlap on {fold}')
    source_bytes.update({alias(source): digest for source, digest in observed.items()})
    targets = Counter(ann['category_id'] for ann in annotations['annotations'] if ordinary(ann))
    if any(targets[category] != seal['ordinary_instances'][str(category)] for category in visible):
        raise ValueError(f'Changed ordinary released target support on {fold}')
    return path, sum(targets[category] for category in visible)


def summarize(rows, target_count, parity):
    gaps = Counter(dict.fromkeys(GAPS, 0))
    sizes = defaultdict(Counter)
    for row in rows:
        gaps[row['first_gap']] += 1
        sizes[row['size']][row['first_gap']] += 1
    return dict(known_targets=target_count, missing_targets=len(rows), first_gaps=dict(gaps),
                first_gaps_by_size=dict(sizes),
                earlier_decoder_coverage=sum(bool(row['earlier_layers']) for row in rows),
                qualifying_seed_query_reached_earlier_layer=sum(
                    row['qualifying_seed_query_reached_earlier_layer'] for row in rows),
                native_parity=parity, rows=rows)


def run(plan, digest, *, preflight):
    participant_plan = read_json(verified(plan['participant_plan']))
    participant_seal = read_json(verified(plan['participant_preflight']))
    manifest_path = verified(participant_plan['manifest']).resolve()
    manifest, _ = stage_files(manifest_path, 0)
    extension = Path(MSDA.__file__).resolve()
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or participant_seal['state'] != 'complete'
            or participant_seal['plan_sha256'] != plan['participant_plan']['sha256']
            or participant_seal['model_forwards'] != 0 or set(plan['folds']) != set(FOLDS)
            or extension.parent != Path.cwd() or file_sha256(extension) != participant_plan['extension_sha256']):
        raise ValueError('Changed registered M protocol, participant lineage, or sm_86 extension')
    root = resolve_image_root(manifest_path, manifest)
    source_bytes = {}
    report = dict(state='complete', protocol='m-owodb', task=1, formal=False,
                  scope='training_source_geometry_attribution', model_forwards=0, optimizer_updates=0,
                  plan_sha256=digest, folds={})
    for fold in FOLDS:
        spec = plan['folds'][fold]
        if spec['control'] != participant_plan['participants'][fold]['control']:
            raise ValueError(f'Changed frozen control on {fold}')
        visible = participant_plan['masks'][fold]
        panel, expected_targets = read_panel(fold, spec, participant_seal['panels'][fold], root, source_bytes, visible)
        model, post, args = arm_inputs(participant_plan, fold, 'control', root)
        proposal = model.detr.transformer.instance_proposals
        if proposal.rank_within_level or proposal.match_encoder_counts or proposal.shortlist_multiplier != 12:
            raise ValueError(f'Changed native proposal ranking on {fold}')
        data = build_calibration_dataset(root, panel, lightweight=args.lightweight)
        archive = torch.load(verified(spec['archived_control_predictions']),
                             map_location='cpu', weights_only=True)['native']
        if len(data) != spec['images'] or set(data.ids) != set(archive):
            raise ValueError(f'Changed archived native Top-50 image identities on {fold}')
        result = dict(images=len(data), known_targets=expected_targets,
                      unrelated_fit_exposed_images=spec['unrelated_fit_exposed_images'])
        if not preflight:
            print(f'Evaluating {fold} geometry', flush=True)
            loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
            batches = [{'image_ids': [image_id]} for image_id in data.ids]
            visible_ids = set(visible)

            def is_target(ann):
                return ann['category_id'] in visible_ids and ordinary(ann)

            rows, _, count, parity = trace(model.to('cuda:0'), post, loader, batches, archive, is_target,
                                           require_exact_native=True)
            if count != expected_targets:
                raise ValueError(f'Changed traced ordinary target support on {fold}')
            result.update(summarize(rows, count, parity))
            report['model_forwards'] += len(data)
        report['folds'][fold] = result
        print(f'Finished {fold} geometry inputs', flush=True)
        del model
    if not preflight and report['model_forwards'] != plan['budget']['model_forwards_at_most']:
        raise ValueError('Changed registered forward budget')
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--preflight-record', type=Path)
    parser.add_argument('--preflight-sha256')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight:
        check = read_json(verified(dict(path=cli.preflight_record, sha256=cli.preflight_sha256)))
        if (check['state'], check['plan_sha256'], check['model_forwards']) != ('complete', cli.plan_sha256, 0):
            raise ValueError('Trace requires the matching zero-forward preflight')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one admitted RTX 3090 by UUID')
    cli.output.mkdir(parents=True, exist_ok=True)
    path = cli.output / ('preflight.json' if cli.preflight else 'comparison.json')
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        report = run(plan, cli.plan_sha256, preflight=cli.preflight)
        report.update(commit=os.environ['TREE_DETR_DIAGNOSTIC_SHA'], gpu_uuid=uuid or None)
        write_json(path, report)


if __name__ == '__main__':
    main()
