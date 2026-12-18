"""Resume one paired diagnostic increment round and score the two sealed M Task 2 panels."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import numpy as np
import torch

from datasets import build_dataset
from main import get_args_parser, load_local_checkpoint, main as train
from models.graph_local.discovery import build, build_discovery_postprocessor, make_ema
from models.graph_local.instance_proposals import geometry_losses, open_proposal_quality
from models.graph_local.routed_adapter import configure_trainable, install_specs
from models.ops.functions.ms_deform_attn_func import MSDA
from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps
from tools.analysis.m_task2_size_capacity import box_size
from tools.owod.diagnostics.diagnose_learning import make_loader
from tools.owod.gnn_calibration import load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.diagnostics.probe_formal_top50_coverage import voc_boxes
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import write_json
from tools.owod.strict_setting import configure_run, validate_checkpoint
from tools.owod.diagnostics.trace_s_task1_proxy_geometry import dense_target_trace


ARMS = ('control', 'positive_rank')
STAGES = ('shortlist', 'active', 'typed_top50')


def arguments(command, parent, digest, arm, output):
    args = get_args_parser().parse_args(command)
    args.resume = str(parent)
    args.output_dir = str(output / arm)
    args.m_task2_rank_diagnostic_sha256 = digest
    args.m_task2_positive_rank = arm == 'positive_rank'
    return args


def verify_quality_gradient(model, criterion, args):
    selector = model.detr.transformer.instance_proposals
    baseline = {name for name, param in model.named_parameters() if param.requires_grad}
    parameters = open_proposal_quality(selector)
    opened = {name for name, param in model.named_parameters() if param.requires_grad} - baseline
    if (len(opened) != len(parameters) or selector.rank_within_level or selector.match_encoder_counts
            or any(param.requires_grad for param in model.detr.transformer.encoder.parameters())
            or any(param.requires_grad for param in model.detr.backbone.parameters())
            or criterion.current_rank_classes != tuple(args.owod_current_class_ids)):
        raise ValueError('The diagnostic requires the same frozen native encoder and the opened quality MLP')

    # Exactly one assigned cell meets the IoU threshold. Other logits form the detached cutoff.
    gt = torch.tensor([[.5, .5, .25, .25]])
    boxes = torch.cat((gt, torch.tensor([[.1, .1, .05, .05]]).repeat(15, 1))).unsqueeze(0).requires_grad_()
    raw = selector.logits(torch.zeros((1, 16, args.hidden_dim)), boxes)
    cutoff_cells = raw[:, 1:] - raw[:, 1:].detach() + raw[:, :1].detach() + 1.
    logits = torch.cat((raw[:, :1], cutoff_cells), dim=1)
    state = dict(boxes=boxes, logits=logits, anchors=boxes.detach(), valid=torch.ones((1, 16), dtype=torch.bool),
                 chosen=torch.zeros((1, 1), dtype=torch.long))
    targets = [dict(labels=torch.tensor([args.owod_current_class_ids[0]]), boxes=gt,
                    source_box_area=torch.tensor([32**2]), source_ordinary=torch.tensor([True]))]
    results = geometry_losses(state, targets, current_rank_classes=criterion.current_rank_classes)
    loss = results['loss_current_positive_rank']
    grad_logits, grad_boxes, *head_grads = torch.autograd.grad(loss, [logits, boxes, *parameters], allow_unused=True)
    norm = sum(grad.abs().sum().item() for grad in head_grads if grad is not None)
    if (not torch.isfinite(loss) or results['current_positive_rank_targets'].item() != 1
            or grad_logits[0, 0].item() != -1. or grad_logits[0, 1:].count_nonzero() or grad_boxes is not None
            or not np.isfinite(norm) or norm == 0.):
        raise ValueError('The positive margin must reach only the opened head through the eligible cell')
    return dict(parameter_names=sorted(opened), parameters=sum(parameter.numel() for parameter in parameters),
                quality_gradient_l1=norm, cutoff_and_box_gradients_zero=True)


def prepare(plan, cli):
    receipt = checked(**plan['training_receipt'])
    fit_plan = checked(**plan['scoring_plan'])
    manifest = checked(**plan['manifest'])
    budget = plan['optimization']
    extension = Path(MSDA.__file__).resolve()
    if (receipt['formal'] or receipt['plan_sha256'] != plan['scoring_plan']['sha256']
            or receipt['heldout_evaluations'] or receipt['author_test_evaluations']
            or extension.parent != Path.cwd() or file_sha256(extension) != receipt['extension_sha256']
            or plan['manifest'] != fit_plan['data_manifest'] or plan['fit'] != fit_plan['fit_inputs']['increment']
            or (manifest['schema_version'], manifest['protocol'], manifest['evaluation']['ap_mode'],
                manifest['evaluation']['iou_threshold']) != (3, 'm-owodb', 'integral', .50)
            or plan['parent'] != receipt['endpoints']['increment']):
        raise ValueError('Changed native fit receipt, schema-3 manifest, parent or sm_86 extension')
    root = resolve_image_root(Path(plan['manifest']['path']).resolve(), manifest)
    previous, current = (manifest['stages'][stage]['classes'] for stage in range(2))
    known = manifest['stages'][1]['active_classes']
    fit = checked(plan['fit']['path'], plan['fit']['sha256'])
    panel_seal = checked(**plan['scoring_materialization'])
    if (not panel_seal['final_seal'] or not panel_seal['source_and_content_disjoint']
            or panel_seal['seal_plan_sha256'] != plan['seal_plan']['sha256']
            or set(panel_seal['panels']) != {'panel-a', 'panel-b'} or set(plan['scoring_panels']) != set(panel_seal['panels'])
            or panel_seal['current_class_ids'] != sorted(current) or panel_seal['previous_class_ids'] != sorted(previous)):
        raise ValueError('Changed independent scoring witness seal')
    blocked = set(map(alias, manifest['evaluation']['image_source_ids']))
    blocked.update(alias(row['owod_source_id']) for row in fit['images'])
    official = set(manifest['splits']['t2_train'])
    panel_bytes, panels = set(), {}
    for name, info in plan['scoring_panels'].items():
        sealed = panel_seal['panels'][name]
        panel = checked(info['path'], info['sha256'])
        pairs = sealed['source_and_sha256']
        sources = [row['owod_source_id'] for row in panel['images']]
        aliases = set(map(alias, sources))
        hashes = set(pairs.values())
        current_targets = sum(ann['category_id'] in current and ordinary(ann) and box_size(ann) != 'small'
                              for ann in panel['annotations'])
        if (info['sha256'] != sealed['sha256'] or set(sources) != pairs.keys() or not set(sources) <= official
                or not len(sources) == len(aliases) == len(hashes) == info['images']
                or blocked & aliases or panel_bytes & hashes or current_targets != info['ordinary_medium_large_current']
                or any(ann['category_id'] not in known for ann in panel['annotations'])
                or any(file_sha256(root / image['file_name']) != pairs[image['owod_source_id']] for image in panel['images'])):
            raise ValueError(f'Changed source bytes, identities or released labels: {name}')
        panel_bytes.update(hashes)
        blocked.update(aliases)
        panels[name] = (info, dict(manifest['evaluation'], test_split='sealed_m_task2_training_sources',
                                  duplicate_test_entries=0, image_source_ids=sources))
    if 2 * sum(info['images'] for info, _ in panels.values()) != budget['terminal_detector_forwards']:
        raise ValueError('Changed paired scoring budget')

    parent = Path(plan['parent']['checkpoint'])
    if file_sha256(parent) != plan['parent']['sha256']:
        raise ValueError('Changed round-6 diagnostic checkpoint')
    payload = load_local_checkpoint(parent)
    if (payload['epoch'] != plan['parent']['epoch'] or payload['lr_scheduler']['last_epoch'] != payload['epoch'] + 1
            or int(payload['discovery_ema']['ema_update_count']) != fit_plan['optimization']['increment']['updates']
            or not payload['model'] or not payload['optimizer']['state']):
        raise ValueError('Missing native detector, optimizer, scheduler or EMA state')
    command = receipt['commands']['increment']
    args = arguments(command, parent, cli.plan_sha256, ARMS[1], cli.output)
    configure_run(args)
    validate_checkpoint(args, payload, resume=True)
    if (args.seed != budget['seed'] or args.batch_size != budget['batch_size'] or args.paper_comparable_protocol
            or args.owod_known_class_ids != known or args.owod_current_class_ids != current or args.owod_previous_class_ids != previous
            or args.owod_max_detections != 50 or args.discovery_scoring != 'focal' or not args.skip_eval
            or not args.graph_routed_adapter or args.graph_localization != 'frozen' or args.sgd
            or args.owod_phase != 'increment' or args.epochs != payload['epoch'] + 1
            or args.lr_drop != payload['lr_scheduler']['step_size'] or args.train_ann != args.val_ann
            or Path(args.train_ann) != Path(plan['fit']['path']).resolve()):
        raise ValueError('Changed round-7 arguments, label order or scorer')
    data = build_dataset('train', args)
    if len(data) != budget['fit_images'] or len(data) != args.batch_size * budget['updates_per_arm']:
        raise ValueError('Changed round-7 fit and optimizer budget')
    verification = {}
    if cli.preflight:
        args.device = 'cpu'
        model, criterion, _ = build(args)
        install_specs(model, payload['args'].graph_adapter_specs)
        model.load_state_dict(payload['model'], strict=True)
        make_ema(model).load_state_dict(payload['discovery_ema'], strict=True)
        configure_trainable(model, current, known, localization=args.graph_localization)
        model.train_discovery()
        groups = payload['optimizer']['param_groups']
        native_count = sum(len(group['params']) for group in groups)
        if native_count != sum(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError('Changed native trainable set before opening the proposal quality MLP')
        verification = verify_quality_gradient(model, criterion, args)
        verification.update(parent_group_counts=[len(group['params']) for group in groups],
                            quality_round7_lr=groups[0]['lr'], fresh_moments=True)
    return dict(command=command, parent=str(parent), fit_images=len(data), updates_per_arm=budget['updates_per_arm'],
                effective_resume_lrs=[group['lr'] for group in payload['optimizer']['param_groups']],
                ema_updates=int(payload['discovery_ema']['ema_update_count'])), root, known, previous, current, panels, verification


@torch.inference_mode()
def score(model, post, root, info, spec, known, previous, current, device):
    data, loader = make_loader(root, info['path'], 1, 0)
    if len(data) != info['images']:
        raise ValueError('Wrong number of sealed scoring images')
    selector = model.detr.transformer.instance_proposals
    predictions, targets = {}, {}
    for samples, (target,) in loader:
        image_id = int(target['image_id'])
        size = target['orig_size'].view(1, 2).to(device)
        h, w = size[0].tolist()
        raw = model(samples.to(device))
        row = post(raw, size)[0]
        row = {key: row[key].cpu() for key in ('boxes', 'labels', 'scores')}
        predictions[image_id] = row
        annotations = [ann for ann in data.coco.imgToAnns[image_id]
                       if ann['category_id'] in current and ordinary(ann) and box_size(ann) != 'small']
        if not annotations:
            continue
        stages = dense_target_trace(annotations, raw['geometry'], selector, size.new_tensor([w, h, w, h]))
        boxes, labels = voc_boxes(row['boxes']), row['labels'].numpy()
        for ann in annotations:
            label = ann['category_id']
            target_key = f'{data.coco.imgs[image_id]["owod_source_id"]}/{ann["owod_source_annotation_id"]}'
            if target_key in targets:
                raise ValueError(f'Duplicate released target: {target_key}')
            iou = stages[ann['id']]
            typed = bool(((overlaps(np.asarray(ann['voc_bbox']), boxes) > .50) & (labels == label)).any())
            targets[target_key] = dict(category=label, shortlist=iou['shortlist'] > .5, active=iou['active'] > .5,
                                       typed_top50=typed)
    if len(targets) != info['ordinary_medium_large_current']:
        raise ValueError('Changed fixed Current target denominator')
    metrics = evaluate_author_benchmark(predictions, data.coco, known, previous, current, spec,
                                        include_current_stats=True, include_previous_stats=True)
    return dict(metrics=metrics, stages={key: sum(row[key] for row in targets.values()) for key in STAGES},
                targets=targets)


def compare(control, candidate, gate):
    if control['targets'].keys() != candidate['targets'].keys():
        raise ValueError('Different target identities in the paired endpoints')
    changes, checks = {}, {}
    for stage in STAGES:
        before, after = ({key for key, row in report['targets'].items() if row[stage]} for report in (control, candidate))
        gain, loss = len(after - before), len(before - after)
        changes[stage] = dict(gained=gain, lost=loss, net=gain - loss)
        gate_stage = {'active': 'active_slot'}.get(stage, stage)
        checks[stage] = gain - loss >= gate[f'minimum_{gate_stage}_hits_gained']
    for group in ('current', 'previous', 'known'):
        key = f'{group}_ap50'
        changes[key] = candidate['metrics'][key] - control['metrics'][key]
    checks['current_ap50'] = changes['current_ap50'] >= gate['minimum_current_ap50_gain']
    checks['previous_ap50'] = changes['previous_ap50'] >= -gate['maximum_previous_ap50_loss']
    return dict(changes=changes, checks=checks, passed=all(checks.values()))


def main(*, source_commit=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    cli.output = cli.output.resolve()
    plan = checked(cli.plan, cli.plan_sha256)
    budget, loss = plan['optimization'], plan['treatment']
    if ((plan['protocol'], plan['task'], plan['phase'], plan['formal'], tuple(budget['arms']), budget['rounds_per_arm'],
         budget['rtx3090_count'], loss['margin_logit'], loss['coefficient'], loss['continuous_iou_strictly_above'],
         loss['minimum_source_area']) != ('m-owodb', 2, 'increment', False, ARMS, 1, 1, .1, 1., .5, 1024)
            or 'extra_preflight' not in plan):
        raise ValueError('Expected the registered one-round positive-rank diagnostic')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use one verified idle RTX 3090 by UUID')
    commit = source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    cli.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cli.output / 'run.lock'), timeout=0):
        target = cli.output / 'comparison.json'
        if target.exists():
            raise FileExistsError(target)
        setup, root, known, previous, current, panels, verification = prepare(plan, cli)
        identity = dict(plan_sha256=cli.plan_sha256, commit=commit, setup=setup, model_forwards=0, optimizer_updates=0)
        preflight = cli.output / 'preflight.json'
        if cli.preflight:
            pin_json(preflight, dict(identity, quality_head=verification))
            print(f'Bound both arms to {setup["parent"]} with {setup["updates_per_arm"]} updates per arm', flush=True)
            return
        recorded = read_json(preflight)
        head = recorded.pop('quality_head')
        if recorded != identity or not head['cutoff_and_box_gradients_zero'] or head['quality_gradient_l1'] <= 0:
            raise ValueError('The pair inputs differ from the completed CPU preflight')
        reports = {}
        for arm in ARMS:
            path = cli.output / arm
            checkpoint = path / 'checkpoint.pth'
            args = arguments(setup['command'], setup['parent'], cli.plan_sha256, arm, cli.output)
            if not checkpoint.exists():
                write_json(cli.output / 'status.json', dict(state='training', arm=arm))
                train(args)
            payload = load_local_checkpoint(checkpoint)
            saved = payload['args']
            if (payload['epoch'] != plan['parent']['epoch'] + 1 or saved.m_task2_rank_diagnostic_sha256 != cli.plan_sha256
                    or saved.m_task2_positive_rank != (arm == ARMS[1]) or saved.resume != setup['parent']
                    or int(payload['discovery_ema']['ema_update_count']) != setup['ema_updates'] + setup['updates_per_arm']):
                raise ValueError(f'Changed paired checkpoint chain: {arm}')
            groups = payload['optimizer']['param_groups']
            if ([len(group['params']) for group in groups[:-1]] != head['parent_group_counts']
                    or len(groups[-1]['params']) != len(head['parameter_names'])
                    or groups[-1]['lr'] != groups[0]['lr']
                    or any(parameter not in payload['optimizer']['state'] for parameter in groups[-1]['params'])):
                raise ValueError(f'Changed or inactive quality-head optimizer group: {arm}')
            status = read_json(path / 'training_complete.json')
            statistics, = [json.loads(line) for line in (path / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
            support = statistics.get('train_current_positive_rank_targets_unscaled', 0.)
            if (status['last_epoch'] != payload['epoch'] or statistics['epoch'] != payload['epoch']
                    or (support > 0) != (arm == ARMS[1])):
                raise ValueError(f'Unexpected terminal round or positive-rank training support: {arm}')
            del payload
            endpoint = path / 'endpoint.json'
            digest = file_sha256(checkpoint)
            arm_identity = dict(arm=arm, plan_sha256=cli.plan_sha256, commit=commit, checkpoint_sha256=digest)
            if endpoint.exists():
                report = read_json(endpoint)
                if report['identity'] != arm_identity:
                    raise ValueError(f'Changed saved scoring identity: {arm}')
            else:
                write_json(cli.output / 'status.json', dict(state='scoring', arm=arm))
                device = torch.device('cuda:0')
                model, _ = load_detector(None, checkpoint, device)
                model.eval()
                post = build_discovery_postprocessor(saved)
                report = dict(identity=arm_identity, mean_rank_targets_per_batch=support,
                              panels={name: score(model, post, root, info, spec, known,
                              previous, current, device) for name, (info, spec) in panels.items()})
                write_json(endpoint, report)
                del model, post
            reports[arm] = dict(path=str(endpoint), sha256=file_sha256(endpoint), report=report)
        paired = {name: compare(*(reports[arm]['report']['panels'][name] for arm in ARMS), plan['gate']) for name in panels}
        write_json(target, dict(state='complete', formal=False, commit=commit, plan_sha256=cli.plan_sha256,
                                arms=reports, panels=paired, passed=all(row['passed'] for row in paired.values())))
        write_json(cli.output / 'status.json', dict(state='complete'))


if __name__ == '__main__':
    main()
