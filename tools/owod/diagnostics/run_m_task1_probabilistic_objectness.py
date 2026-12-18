"""Fit query-space objectness on sealed masked M Task 1 training cohorts."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch import nn

from models.graph_local.discovery import balanced_bce, build
from models.graph_local.discovery_candidates import flip_samples, mine_candidates
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import atomic_torch_save, set_seed
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import FOLDS, METRICS, checked_arm_state
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.screening_data import subset, write_json
from util.box_ops import box_cxcywh_to_xyxy


class QueryObjectness(nn.Module):
    """Calibrate diagonal Gaussian query energy against trusted proposals."""

    def __init__(self, dimensions):
        super().__init__()
        self.location = nn.Parameter(torch.zeros(dimensions))
        self.log_variance = nn.Parameter(torch.zeros(dimensions))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        log_var = self.log_variance.clamp(-4., 4.)
        energy = .5 * ((features - self.location).square() * (-log_var).exp()).mean(-1)
        return self.bias - energy, energy + .5 * log_var.mean()


class ScoredDetector(nn.Module):
    def __init__(self, model, head):
        super().__init__()
        self.model = model
        self.head = head

    def forward(self, samples):
        outputs = self.model(samples)
        correction, _ = self.head(outputs['query_features'])
        outputs['pred_objectness'] = outputs['pred_objectness'] + correction.clamp(-2., 2.)
        return outputs


class QuotaPreservingPostprocess(nn.Module):
    def __init__(self, native, head):
        super().__init__()
        self.native = native
        self.head = head

    def candidate_scores(self, outputs):
        native_scores, categories, _ = self.native.candidate_scores(outputs)
        unknown_probability = self.head(outputs['query_features']).squeeze(-1).sigmoid()
        known = (native_scores[..., :-1] * (2. * (1. - unknown_probability[..., None]))).clamp(max=1.)
        unknown = (native_scores[..., -1] * (2. * unknown_probability)).clamp(max=1.)
        return torch.cat((known, unknown[..., None]), dim=-1), categories, unknown

    @torch.no_grad()
    def forward(self, outputs, sizes, *, include_top_indices=False):
        native = self.native(outputs, sizes)
        probabilities, categories, unknown = self.candidate_scores(outputs)
        n = categories.numel()
        results = []
        for i, (prediction, scores, uq) in enumerate(zip(native, probabilities, unknown, strict=True)):
            quota = int((prediction['labels'] == 91).sum())
            known = scores[:, :-1].flatten().topk(len(prediction['labels']) - quota).indices
            known_positions = (known // (n - 1)) * n + known % (n - 1)
            unknown_positions = uq.topk(quota).indices * n + n - 1
            positions = torch.cat((known_positions, unknown_positions))
            flat = scores.flatten()
            positions = positions[flat[positions].argsort(descending=True, stable=True)]
            queries = positions // n
            h, w = sizes[i].unbind()
            boxes = box_cxcywh_to_xyxy(outputs['pred_boxes'][i, queries]) * torch.stack((w, h, w, h))
            result = dict(boxes=boxes, labels=categories[positions % n], scores=flat[positions],
                          unknown_scores=uq[queries], unknown_mask=uq[queries] >= self.native.unknown_threshold)
            if include_top_indices:
                result['top_indices'] = positions
            results.append(result)
        return results


def supervision(model, criterion, samples, targets):
    outputs = model(samples)
    teacher = model.forward_teacher(flip_samples(samples), purpose='discovery')
    matched = criterion.matcher(outputs, targets)
    native = mine_candidates(outputs, targets, matched, criterion.known_ids, teacher,
                             criterion.top_k, criterion.saliency_threshold, criterion.consistency_threshold,
                             saliency_top_points=criterion.saliency_top_points,
                             saliency_match_count=criterion.saliency_match_count)
    weights = native['weights'].masked_fill(~native['pseudo'], 0.)
    promoted_weights, promoted_ids = weights.topk(2, dim=1)
    pseudo = torch.zeros_like(weights).scatter_(1, promoted_ids, promoted_weights)
    positive = torch.zeros_like(native['pseudo'])
    for image, (queries, _) in enumerate(matched):
        positive[image, queries] = True
    background = native['background'] & ~positive & (pseudo == 0)
    return outputs['query_features'], positive, pseudo, background


def train_head(model, criterion, head, loader, device, fold, preserve_quota):
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    totals = Counter(known=0, pseudo=0, background=0)
    for step, (samples, targets) in enumerate(loader, 1):
        targets = [{key: item[key].to(device) for key in ('boxes', 'labels')} for item in targets]
        with torch.no_grad():
            embedding, positive, pseudo, background = supervision(model, criterion, samples.to(device), targets)
        if preserve_quota:
            weights = positive.to(embedding.dtype) + pseudo
            loss = balanced_bce(head(embedding).squeeze(-1), (pseudo > 0).float(), weights)
        else:
            correction, nll = head(embedding)
            foreground = positive | (pseudo > 0)
            weights = positive.to(embedding.dtype) + pseudo + background.to(embedding.dtype)
            loss = balanced_bce(correction, foreground.float(), weights)
            loss = loss + .1 * nll[positive].sum() / positive.sum().clamp_min(1)
        if not loss.isfinite():
            raise ValueError(f'Nonfinite query-head loss at {fold}/{step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(known=int(positive.sum()), pseudo=int((pseudo > 0).sum()), background=int(background.sum()))
        if step == 1 or step % 32 == 0 or step == len(loader):
            print(f'Epoch: [0] [{step}/{len(loader)}] {fold} query-head loss={float(loss.detach()):.5f} {dict(totals)}',
                  flush=True)
    if not all(totals.values()):
        raise ValueError(f'Insufficient trusted supervision on {fold}: {dict(totals)}')
    return dict(totals)


def run(args, seal, plan, commit, gpu):
    manifest_path = verified(plan['manifest']).resolve()
    manifest = checked(**plan['manifest'])
    locked = checked(**plan['locked_parent'])
    extension = Path(MSDA.__file__).resolve()
    if ((seal['state'], seal['protocol'], seal['task'], seal['formal'], seal['model_forwards'],
         seal['optimizer_updates']) != ('complete', 'm-owodb', 1, False, 0, 0)
            or manifest['evaluation']['ap_mode'] != 'integral'
            or locked['locked_inference_rule'] != 'native_representative_refill'
            or extension.parent != Path.cwd() or file_sha256(extension) != plan['extension_sha256']):
        raise ValueError('Wrong independent seal, scoring protocol or CUDA extension')
    root = resolve_image_root(manifest_path, manifest)
    device = torch.device('cuda:0')
    variant = 'quota' if args.preserve_quota else 'density'
    result = dict(state='running', protocol='m-owodb', task=1, formal=False, proxy_only=True,
                  commit=commit, gpu=gpu, seal_sha256=args.seal_sha256, variant=variant, gate=dict(
                      known_ap50_loss_max_pp=.3, u_recall_gain_min_pp=3, a_ose_strictly_lower=True),
                  author_test_evaluations=0, folds={})
    for index, fold in enumerate(FOLDS):
        config, prefix, backbone = checked_arm_state(plan, fold, 'control')
        visible = plan['masks'][fold]
        source_fit = checked(**plan['fit'][fold])
        generator = torch.Generator().manual_seed(20261206 + index)
        selected = torch.randperm(len(source_fit['images']), generator=generator)[:512].tolist()
        source_ids = {source_fit['images'][i]['owod_source_id'] for i in selected}
        folder = args.output / fold
        fit_path = folder / 'fit.json'
        write_json(fit_path, subset(source_fit, source_ids, set(visible)))
        dataset, train = make_loader(root, fit_path, batch=2, workers=2)
        panel = seal['panels'][fold]
        annotation = verified(panel['annotation'])
        payload = checked(**panel['annotation'])
        checked_sources = {row['owod_source_id']: file_sha256(root / row['file_name']) for row in payload['images']}
        if (len(dataset) != 512 or len(checked_sources) != 192 or checked_sources != panel['source_bytes']
                or source_ids & checked_sources.keys()):
            raise ValueError(f'Changed or overlapping fit and score panels for {fold}')
        holdout, _ = make_loader(root, annotation, batch=1, workers=0)
        config.device, config.coco_path, config.backbone_weights = 'cpu', str(root), str(backbone)
        set_seed(config.seed)
        model, criterion, processors = build(config)
        model.load_state_dict(prefix['model'], strict=True)
        model.to(device).eval().requires_grad_(False)
        criterion.to(device)
        post = processors['bbox']
        if not model.known_ids == criterion.known_ids == post.known_ids == visible:
            raise ValueError(f'Changed model class mask: {fold}')
        if args.preserve_quota:
            head = nn.Linear(config.hidden_dim, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        else:
            head = QueryObjectness(config.hidden_dim)
        head.to(device)
        counts = train_head(model, criterion, head, train, device, fold, args.preserve_quota)
        head_path = folder / f'{variant}.pt'
        atomic_torch_save(dict(model=head.state_dict(), seal=args.seal_sha256, fold=fold), head_path)
        score_entry = dict(source_ids=list(checked_sources), mixed_images=panel['mixed_images'])
        arms = (dict(control=(model, post), quota=(model, QuotaPreservingPostprocess(post, head).eval()))
                if args.preserve_quota else dict(control=(model, post), density=(ScoredDetector(model, head).eval(), post)))
        metrics = {}
        for name, (detector, postprocessor) in arms.items():
            scored = score_fold(name, detector, postprocessor, holdout, score_entry, visible, manifest['evaluation'],
                                device, dict(gate=plan['refill_gate']), select_native_representative_refill,
                                folder, test_split=f'sealed_m_task1_{variant}')
            metrics[name] = {key: scored['metrics']['candidate'][key] for key in METRICS}
        if args.preserve_quota:
            counts_by_image = {}
            for name in arms:
                scored_path = folder / f'{name}-predictions.pt'
                saved = torch.load(scored_path, map_location='cpu', weights_only=True)['candidate']
                counts_by_image[name] = {image: int((row['labels'] == 91).sum()) for image, row in saved.items()}
            if counts_by_image['control'] != counts_by_image[variant]:
                raise ValueError(f'Native unknown count changed in {fold}')
        delta = {key: metrics[variant][key] - metrics['control'][key] for key in METRICS}
        passed = delta['known_ap50'] >= -.003 and delta['u_recall'] >= .03 and delta['a_ose'] < 0
        report = dict(metrics=metrics, delta=delta, passed=passed, supervision=counts,
                      head_sha256=file_sha256(head_path), fit_sha256=file_sha256(fit_path), optimizer_updates=len(train),
                      exact_native_unknown_count_per_image=args.preserve_quota)
        write_json(folder / 'endpoint.json', report)
        result['folds'][fold] = report
        write_json(args.output / 'progress.json', result)
        del model, prefix, head, arms
    result.update(state='complete', passed=all(fold['passed'] for fold in result['folds'].values()))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preserve-quota', action='store_true')
    args = parser.parse_args()
    seal = checked(args.seal, args.seal_sha256)
    plan = checked(**seal['plan'])
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one admitted RTX 3090')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'run.lock'), timeout=0):
        endpoint = args.output / 'comparison.json'
        if endpoint.exists():
            raise FileExistsError(endpoint)
        result = run(args, seal, plan, commit, gpu)
        write_json(endpoint, result)
        print(f'Completed paired objectness checks: passed={result["passed"]}', flush=True)


if __name__ == '__main__':
    main()
