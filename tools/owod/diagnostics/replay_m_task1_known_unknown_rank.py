"""Screen a fixed two-way novelty rank fit against the frozen M Task 1 control."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path

from filelock import FileLock
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from models.graph_local.discovery import known_unknown_log_ratio, matched_known_ranking_loss
from models.graph_local.discovery_candidates import flip_samples, mine_candidates
from models.matcher import build_matcher
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, arm_inputs
from tools.owod.diagnostics.replay_m_task1_shortlist_pair import STRICT_GATE
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import select_native_representative_refill
from tools.owod.diagnostics.run_s_task1_fresh_reference import atomic_torch_save
from tools.owod.screening_data import write_json
from util.misc import collate_fn


def fit(model, data, cfg, visible, plan, fold):
    matcher = build_matcher(cfg).cuda()
    head = deepcopy(model.affinity_graph.novelty).requires_grad_(True)
    optim = torch.optim.AdamW(head.parameters(), lr=plan['lr'], weight_decay=plan['weight_decay'])
    counts = Counter(known=0, pseudo=0, optimizer_updates=0)
    for step, (samples, batch_targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        samples = samples.to('cuda:0')
        target = {key: batch_targets[0][key].cuda() for key in ('boxes', 'labels')}
        if not set(target['labels'].tolist()) <= set(visible):
            raise ValueError('The fitter received an unreleased category')
        with torch.no_grad():
            values, features = capture(model, samples)
            teacher = model.forward_teacher(flip_samples(samples), purpose='discovery')
            indices = matcher(values, [target])
            pseudo = mine_candidates(values, [target], indices, visible, teacher, cfg.discovery_top_k,
                                     cfg.discovery_saliency_threshold, cfg.discovery_consistency_threshold,
                                     saliency_top_points=getattr(cfg, 'discovery_saliency_top_points', None),
                                     saliency_match_count=getattr(cfg, 'discovery_saliency_match_count', False))
            queries, ground_truth = indices[0]
            mask = pseudo['pseudo'][0] & (pseudo['weights'][0] > 0)
            logits = values['pred_logits'][0]

        novelty = head(features[0]).squeeze(-1)
        known_ratio = known_unknown_log_ratio(logits[queries], novelty[queries],
                                              target['labels'][ground_truth], visible, 'focal')
        unknown_ratio = F.logsigmoid(logits[mask][:, visible].amax(-1)) - F.logsigmoid(novelty[mask])
        known_loss = matched_known_ranking_loss(known_ratio)
        pseudo_loss = (F.softplus(unknown_ratio) * pseudo['weights'][0, mask]).sum() / mask.sum().clamp_min(1)
        loss = known_loss + pseudo_loss
        if not loss.isfinite():
            raise ValueError(f'Nonfinite novelty rank loss on {fold} at step {step}')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        counts.update(known=len(queries), pseudo=int(mask.sum()), optimizer_updates=1)
        if step == 1 or step % 128 == 0:
            print(f'Epoch: [0] [{step}/{len(data)}] {fold} novelty rank fit {dict(counts)}', flush=True)
    if not counts['known'] or not counts['pseudo']:
        raise ValueError(f'Both supervision directions must occur on {fold}')
    if not all(parameter.isfinite().all() for parameter in head.parameters()):
        raise ValueError(f'Nonfinite fitted novelty head on {fold}')
    return head.eval(), counts


def capture(model, samples):
    features = []

    def observe(_module, inputs, _outputs):
        features.append(inputs[0])

    with model.affinity_graph.novelty.register_forward_hook(observe):
        values = model(samples)
    embedding, = features
    return values, embedding


@torch.inference_mode()
def score(model, head, post, data, visible, evaluation, frozen, output, fold):
    if any(set(rows) != set(data.ids) for rows in frozen.values()):
        raise ValueError(f'Archived baseline identity changed on {fold}')
    predictions = {'native': {}, 'candidate': {}}
    for step, (samples, targets) in enumerate(DataLoader(data, batch_size=1, collate_fn=collate_fn), 1):
        image_id = int(targets[0]['image_id'])
        size = targets[0]['orig_size'].cuda()
        values, features = capture(model, samples.to('cuda:0'))
        canonical = post(values, size[None])[0]
        before = select_native_representative_refill(post, values, size, visible, canonical)
        for key, rows in zip(('native', 'candidate'), before[:2], strict=True):
            if any(not torch.equal(t, frozen[key][image_id][name]) for name, t in rows.items()):
                raise ValueError(f'Archived {key} parity failed on {fold} image {image_id}')
        updated = dict(values, pred_novelty=head(features).squeeze(-1))
        canonical = post(updated, size[None])[0]
        native, candidate, _ = select_native_representative_refill(post, updated, size, visible, canonical)
        predictions['native'][image_id] = native
        predictions['candidate'][image_id] = candidate
        if step == 1 or step % 64 == 0:
            print(f'Evaluating {fold} {step}/{len(data)} images', flush=True)

    def metrics(rows):
        return evaluate_author_benchmark(rows, data.coco, visible, [], visible, evaluation,
                                         include_current_stats=True)

    baseline = metrics(frozen['candidate'])
    treatment = metrics(predictions['candidate'])
    delta = {key: treatment[key] - baseline[key] for key in
             ('known_ap50', 'u_recall', 'a_ose', 'unknown_precision', 'unknown_predictions', 'wi')}
    checks = dict(known_ap50=delta['known_ap50'] > 0, u_recall=delta['u_recall'] > 0, a_ose=delta['a_ose'] < 0)
    atomic_torch_save(predictions, output / f'{fold}-predictions.pt')
    return dict(baseline=baseline, candidate=treatment, delta=delta, checks=checks, passed=all(checks.values()))


def run(plan, output, commit, uuid, digest):
    inputs = read_json(verified(plan['capacity_plan']))
    seal = read_json(verified(plan['capacity_preflight']))
    report = read_json(verified(plan['evidence']))
    locked = read_json(verified(plan['locked_preregistration']))
    if (plan['gate'] != STRICT_GATE or plan['mechanism'] != 'paired_known_unknown_novelty_rank'
            or any(plan[key] != locked[key] for key in ('gate', 'mechanism', 'fit_config', 'budget'))
            or not report['replicated']['wrong_leading_class']
            or (seal['state'], seal['plan_sha256']) != ('complete', plan['capacity_plan']['sha256'])
            or report['seal_sha256'] != plan['capacity_preflight']['sha256']):
        raise ValueError('Changed registered mechanism, attribution or sealed panels')
    manifest_path = verified(inputs['manifest']).resolve()
    manifest, _ = stage_files(manifest_path, 0)
    extension = Path(MSDA.__file__).resolve()
    if (manifest['protocol'] != 'm-owodb' or manifest['evaluation']['ap_mode'] != 'integral'
            or extension.parent != Path.cwd() or file_sha256(extension) != inputs['extension_sha256']):
        raise ValueError('Changed M protocol or pinned sm_86 extension')
    root = resolve_image_root(manifest_path, manifest)
    holdout_sources = {alias(s) for panel in seal['panels'].values() for s in panel['source_bytes']}
    holdout_bytes = {b for panel in seal['panels'].values() for b in panel['source_bytes'].values()}
    author_sources = set(map(alias, manifest['evaluation']['image_source_ids']))
    official_fit = set(manifest['splits']['t1_train'])
    cfg_fit = plan['fit_config']
    fits, scores = {}, {}
    for fold in FOLDS:
        visible = inputs['masks'][fold]
        fit_annotation = verified(inputs['fit'][fold])
        fit_rows = read_json(fit_annotation)
        model, post, cfg = arm_inputs(inputs, fold, 'control', root)
        fit_data = build_calibration_dataset(root, fit_annotation, lightweight=cfg.lightweight)
        ids = torch.randperm(len(fit_data), generator=torch.Generator().manual_seed(cfg_fit['sampling_seed']))
        ids = ids[:cfg_fit['images_per_fold']].tolist()
        images = [fit_data.coco.imgs[fit_data.ids[i]] for i in ids]
        sources = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images}
        aliases = set(map(alias, sources))
        if (len(aliases) != cfg_fit['images_per_fold'] or not sources.keys() <= official_fit
                or aliases & (holdout_sources | author_sources) or set(sources.values()) & holdout_bytes
                or {ann['category_id'] for ann in fit_rows['annotations']} != set(visible)):
            raise ValueError(f'Changed official fit selection or held-out isolation on {fold}')
        head, counts = fit(model.cuda().requires_grad_(False), Subset(fit_data, ids), cfg, visible, cfg_fit, fold)
        head_path = output / f'{fold}-novelty-head.pt'
        atomic_torch_save(dict(novelty=head.state_dict(), fold=fold, plan_sha256=digest), head_path)
        fits[fold] = dict(counts, fit_annotation=inputs['fit'][fold], selected_source_bytes=sources,
                          head_path=head_path.name, head_sha256=file_sha256(head_path))
        write_json(output / f'{fold}-fit.json', fits[fold])

        panel = seal['panels'][fold]
        annotation = verified(panel['annotation'])
        images = read_json(annotation)['images']
        if {row['owod_source_id']: file_sha256(root / row['file_name']) for row in images} != panel['source_bytes']:
            raise ValueError(f'Changed sealed image bytes on {fold}')
        data = build_calibration_dataset(root, annotation, lightweight=cfg.lightweight)
        specification = dict(manifest['evaluation'], test_split='sealed_m_task1_final_box_typing_training_source',
                             duplicate_test_entries=0, image_source_ids=[row['owod_source_id'] for row in images])
        record = plan['attribution_predictions'][fold]
        frozen = torch.load(verified(record), map_location='cpu', weights_only=True)
        scores[fold] = score(model, head, post, data, visible, specification, frozen, output, fold)
        del head, model
    updates = sum(fit_record['optimizer_updates'] for fit_record in fits.values())
    if (updates != plan['budget']['optimizer_updates'] or 2 * updates != plan['budget']['fit_model_forwards']
            or sum(len(panel['source_bytes']) for panel in seal['panels'].values())
            != plan['budget']['score_model_forwards']):
        raise ValueError('Changed registered fit or scoring budget')
    return dict(state='complete', protocol='m-owodb', task=1, formal=False, proxy_only=True, commit=commit,
                gpu_uuid=uuid, plan_sha256=digest, optimizer_updates=updates, selector=STRICT_GATE['selector'],
                folds=scores, passed=all(row['passed'] for row in scores.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified RTX 3090 by UUID')
    plan = read_json(verified(dict(path=args.plan, sha256=args.plan_sha256)))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'comparison.json'
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        if path.exists():
            raise FileExistsError(path)
        write_json(path, run(plan, args.output, os.environ['TREE_DETR_DIAGNOSTIC_SHA'], uuid, args.plan_sha256))


if __name__ == '__main__':
    main()
