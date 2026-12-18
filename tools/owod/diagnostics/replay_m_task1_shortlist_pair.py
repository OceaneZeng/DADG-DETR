"""Score the fixed M Task 1 pre-shortlist NMS change on two sealed panels."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from models.graph_local import instance_proposals
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import overlaps
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, METRICS, arm_inputs
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.screening_data import write_json
from tools.owod.diagnostics.trace_m_task1_author_geometry import author_boxes
from util.box_ops import box_cxcywh_to_xyxy


STRICT_GATE = {
    'known_ap50_delta': 'strictly positive', 'u_recall_delta': 'strictly positive',
    'a_ose_delta': 'strictly negative', 'require_each_fold': True,
    'selector': 'native_representative_refill',
}


@contextmanager
def pre_shortlist_suppression():
    native = instance_proposals.select_encoder_cells
    counts = Counter(calls=0, fallback=0, changed=0)

    def choose(boxes, valid_ids, scores, quota, shortlist_multiplier=12):
        counts['calls'] += 1
        control = native(boxes, valid_ids, scores, quota, shortlist_multiplier)
        if not len(control):
            return control
        corners = box_cxcywh_to_xyxy(boxes[valid_ids]).float()
        scores = scores[valid_ids].float()
        if not corners.isfinite().all() or not scores.isfinite().all():
            raise ValueError('Nonfinite valid encoder proposals')
        shortlist = instance_proposals.nms(corners, scores, .50)[:quota * shortlist_multiplier]
        keep = instance_proposals.nms(corners[shortlist], scores[shortlist], .60)[:len(control)]
        if len(keep) < len(control):
            counts['fallback'] += 1
            return control
        selected = valid_ids[shortlist[keep]]
        counts['changed'] += not torch.equal(selected, control)
        return selected

    instance_proposals.select_encoder_cells = choose
    try:
        yield counts
    finally:
        instance_proposals.select_encoder_cells = native


def summarize_geometry(coco, visible, image_id, out, size):
    geometry = out['geometry']
    live = geometry['active'][0]
    selected = geometry['boxes'][0, geometry['chosen'][0, live]]
    final = out['pred_boxes'][0]
    if not selected.isfinite().all() or not final.isfinite().all() or not out['pred_logits'].isfinite().all():
        raise ValueError(f'Nonfinite selected boxes or decoder predictions on image {image_id}')
    selected, final = author_boxes(selected, size), author_boxes(final, size)
    known = [np.asarray(ann['voc_bbox']) for ann in coco.imgToAnns[image_id]
             if ann['category_id'] in visible and ordinary(ann)]
    return {
        'active_encoder_queries': int(live.sum()),
        'ordinary_known_targets': len(known),
        'selected_encoder_covered': sum(bool((overlaps(truth, selected) > .50).any()) for truth in known),
        'final_decoder_covered': sum(bool((overlaps(truth, final) > .50).any()) for truth in known),
    }


def run(plan, output, digest, commit):
    inputs = read_json(verified(plan['capacity_plan']))
    seal = read_json(verified(plan['capacity_preflight']))
    registered = read_json(verified(plan['preregistration']))
    if (commit != plan['source_commit'] or registered['gate'] != STRICT_GATE
            or inputs['independent_pair_gate'] != STRICT_GATE or seal['state'] != 'complete'
            or seal['commit'] != inputs['source_commit'] or seal['plan_sha256'] != plan['capacity_plan']['sha256']
            or (seal['model_forwards'], seal['optimizer_updates']) != (0, 0)):
        raise ValueError('Changed preregistration or zero-forward capacity seal')
    manifest_path = verified(inputs['manifest']).resolve()
    manifest, _ = stage_files(manifest_path, 0)
    extension = Path(MSDA.__file__).resolve()
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or extension.parent != Path.cwd() or file_sha256(extension) != inputs['extension_sha256']):
        raise ValueError('Changed M protocol or registered sm_86 extension')
    root = resolve_image_root(manifest_path, manifest)
    device = torch.device('cuda:0')
    report = dict(state='complete', protocol='m-owodb', task=1, formal=False, proxy_only=True,
                  commit=commit, plan_sha256=digest, capacity_preflight=plan['capacity_preflight'],
                  selector=STRICT_GATE['selector'], gate=STRICT_GATE, model_forwards=0, optimizer_updates=0, folds={})
    source_aliases, source_bytes = set(), set()
    for fold in FOLDS:
        panel = seal['panels'][fold]
        annot = verified(panel['annotation'])
        images = read_json(annot)['images']
        sources = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images}
        aliases, hashes = set(map(alias, sources)), set(sources.values())
        if (sources != panel['source_bytes'] or len(aliases) != inputs['images_per_fold']
                or len(hashes) != len(aliases) or aliases & source_aliases or hashes & source_bytes):
            raise ValueError(f'Changed or overlapping sealed scoring panel on {fold}')
        source_aliases.update(aliases)
        source_bytes.update(hashes)
        visible = inputs['masks'][fold]
        model, post, args = arm_inputs(inputs, fold, 'control', root)
        proposals = model.detr.transformer.instance_proposals
        if proposals.rank_within_level or proposals.match_encoder_counts or proposals.shortlist_multiplier != 12:
            raise ValueError(f'Changed native proposal selection on {fold}')
        model.to(device)
        data = build_calibration_dataset(root, annot, lightweight=args.lightweight)
        entry = dict(source_ids=[row['owod_source_id'] for row in images], mixed_images=panel['mixed_images'])
        arms, geometry = {}, {}
        for arm in ('control', 'pre_shortlist_nms'):
            by_image = {}

            def observe(image_id, values, size):
                by_image[image_id] = summarize_geometry(data.coco, visible, image_id, values, size)

            def score():
                return score_fold(f'{fold}-{arm}', model, post, data, entry, visible, manifest['evaluation'],
                                  device, dict(gate=inputs['refill_gate']), select_native_representative_refill,
                                  output, test_split='sealed_m_task1_shortlist_pair_training_source', observe=observe)

            if arm == 'control':
                result = score()
            else:
                with pre_shortlist_suppression() as selection:
                    result = score()
                if selection['calls'] != len(data):
                    raise ValueError(f'Changed bounded intervention count on {fold}')
            if set(by_image) != set(data.ids) or len(by_image) != len(sources):
                raise ValueError(f'Incomplete geometry readout on {fold}/{arm}')
            arms[arm] = {key: result['metrics']['candidate'][key] for key in METRICS}
            geometry[arm] = by_image
            report['model_forwards'] += len(data)
        before, after = geometry['control'], geometry['pre_shortlist_nms']
        if any(before[image]['active_encoder_queries'] != after[image]['active_encoder_queries'] for image in before):
            raise ValueError(f'Changed actual active encoder count on {fold}')
        summary = {}
        for arm, records in geometry.items():
            totals = Counter()
            for metrics in records.values():
                totals.update(metrics)
            summary[arm] = dict(totals)
        deltas = {key: arms['pre_shortlist_nms'][key] - arms['control'][key] for key in METRICS}
        gates = {key: deltas[key] > 0 for key in ('known_ap50', 'u_recall')}
        gates['a_ose'] = deltas['a_ose'] < 0
        report['folds'][fold] = dict(images=len(data), metrics=arms, deltas=deltas, gates=gates,
                                     passed=all(gates.values()), geometry=summary, selection=dict(selection),
                                     unrelated_fit_exposed_images=panel['unrelated_fit_exposed_images'])
        write_json(output / f'{fold}-geometry.json', geometry)
        del model
    if report['model_forwards'] != plan['model_forwards']:
        raise ValueError('Did not execute the registered forward budget')
    report['passed'] = all(fold['passed'] for fold in report['folds'].values())
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one admitted RTX 3090 by UUID')
    cli.output.mkdir(parents=True, exist_ok=True)
    path = cli.output / 'comparison.json'
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        report = run(plan, cli.output, cli.plan_sha256, os.environ['TREE_DETR_DIAGNOSTIC_SHA'])
        report['gpu_uuid'] = uuid
        write_json(path, report)


if __name__ == '__main__':
    main()
