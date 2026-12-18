"""Train the registered objectness and novelty pair on sealed M Task 1 folds."""

from argparse import ArgumentParser, Namespace
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import set_seed
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import METRICS
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.diagnostics.run_m_task1_known_iou_quality import model_fingerprint
from tools.owod.diagnostics.run_m_task1_masked_iou_quality import FOLDS, inputs_for
from tools.owod.diagnostics.run_s_task1_fresh_reference import fit, pin_json
from tools.owod.screening_data import write_json


ARMS = ('control', 'joint')


def build_arm(args, treatment, output):
    config = Namespace(**{**vars(args), 'device': 'cpu', 'output_dir': str(output),
                          'discovery_ambiguous_objectness_weight': treatment['ambiguous_objectness_weight'],
                          'discovery_duplicate_novelty_iou': treatment['duplicate_novelty_iou']})
    if (config.lr, config.lr_backbone, config.lightweight, config.discovery_warmup,
            config.discovery_saliency_threshold, config.discovery_duplicate_rank_coef,
            config.discovery_objectness_loss) != (5e-5, 5e-6, False, 1, .65, 0., 'balanced-bce'):
        raise ValueError('Expected the registered full-resolution native discovery optimization')
    pin_json(output / 'args.json', vars(config))
    set_seed(config.seed)
    model, criterion, processors = build(config)
    model.detr.backbone.requires_grad_(True)
    model.detr.transformer.decoder.requires_grad_(True)
    post = processors['bbox']
    if (model.known_ids != config.owod_known_class_ids or criterion.known_ids != model.known_ids
            or post.known_ids != model.known_ids or post.max_detections != 50 or post.scoring != 'focal'):
        raise ValueError('Changed native Top-50 inference or released-class mask')
    trainable = {name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                 for name, module in (('backbone', model.detr.backbone), ('decoder', model.detr.transformer.decoder))}
    if not all(trainable.values()):
        raise ValueError('Both the backbone and the decoder must take optimizer updates')
    initialization = dict(model_sha256=model_fingerprint(model), trainable_parameters=trainable,
                          args_sha256=file_sha256(output / 'args.json'))
    return config, model, criterion, post, initialization


def paired_difference(arms, gate):
    baseline, candidate = (arms[arm]['metrics']['refill'] for arm in ARMS)
    if baseline['unknown_gt'] != candidate['unknown_gt'] or not baseline['unknown_gt']:
        raise ValueError('Paired open-set metrics require an identical nonempty held-out target set')
    delta = {key: candidate[key] - baseline[key] for key in METRICS if key != 'unknown_gt'}
    checks = dict(u_recall=100 * delta['u_recall'] >= gate['u_recall_min_pp'],
                  known_ap50=100 * delta['known_ap50'] >= gate['known_ap50_min_pp'],
                  a_ose=candidate['a_ose'] < baseline['a_ose'] and
                  candidate['a_ose'] <= baseline['a_ose'] * (1 + gate['aose_relative_max']),
                  unknown_precision=delta['unknown_precision'] > 0)
    return dict(deltas=delta, checks=checks, passed=all(checks.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    output = cli.output.resolve()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    if ((plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations']) != ('m-owodb', 1, False, 0)
            or plan['arms'] != {'control': {'ambiguous_objectness_weight': 1., 'duplicate_novelty_iou': None},
                                'joint': {'ambiguous_objectness_weight': .15, 'duplicate_novelty_iou': .5}}
            or plan['budget']['rounds_per_arm'] != 16 or plan['budget']['effective_batch'] != 2
            or plan['budget']['steps_per_round'] != 1024 or plan['inference']['rule'] != 'native_representative_refill'):
        raise ValueError('Unexpected experiment treatment, schedule, or fixed inference rule')
    ext = Path(MSDA.__file__).resolve()
    if ext.parent != Path.cwd() or file_sha256(ext) != plan['extension_sha256']:
        raise ValueError('Use the registered server CUDA extension')
    gpu = plan['resources']['gpu_uuid']
    if not cli.preflight and (os.environ.get('CUDA_VISIBLE_DEVICES') != gpu or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Use the admitted RTX 3090 by its registered UUID')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, extension_sha256=plan['extension_sha256'],
                    torch_version=str(torch.__version__), gpu=gpu, protocol='m-owodb', task=1,
                    formal=False, author_test_evaluations=0)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        preflight = output / 'preflight.json'
        cohorts = inputs_for(plan, output)
        if cli.preflight:
            initials = {}
            for fold in FOLDS:
                args, train, holdout = cohorts[fold]
                initials[fold] = {}
                if len(holdout) != plan['budget']['endpoint_images_per_arm'] or len(train) != 2048:
                    raise ValueError('The fit or holdout loader changed size')
                for arm in ARMS:
                    _, model, criterion, post, initial = build_arm(args, plan['arms'][arm], output / fold / arm)
                    initials[fold][arm] = initial
                    del model, criterion, post
                if initials[fold]['control']['model_sha256'] != initials[fold]['joint']['model_sha256']:
                    raise ValueError(f'Paired initial weights differ on {fold}')
            pin_json(preflight, dict(identity, initialization=initials))
            print(f'Validated both sealed folds and shared DINO initializations: {preflight}', flush=True)
            return

        pinned = read_json(preflight)
        if any(pinned.get(k) != value for k, value in identity.items()):
            raise ValueError('Training inputs differ from the completed preflight')
        comparison = output / 'comparison.json'
        if comparison.is_file():
            raise FileExistsError(comparison)
        device = torch.device('cuda:0')
        report = dict(identity, state='running', folds={}, paired={})
        for fold in FOLDS:
            args, train, holdout = cohorts[fold]
            results = report['folds'][fold] = {}
            for arm in ARMS:
                folder = output / fold / arm
                config, model, criterion, post, initial = build_arm(args, plan['arms'][arm], folder)
                if initial != pinned['initialization'][fold][arm]:
                    raise ValueError(f'Changed before the first optimizer step: {fold}/{arm}')
                arm_identity = dict(identity, fold=fold, arm=arm, initialization=initial)
                endpoint = folder / 'endpoint.json'
                if endpoint.is_file():
                    row = read_json(endpoint)
                    if row['identity'] != arm_identity or file_sha256(folder / row['checkpoint']) != row['checkpoint_sha256']:
                        raise ValueError(f'Changed archived endpoint: {fold}/{arm}')
                else:
                    print(f'Training {fold}/{arm} for {config.epochs} rounds', flush=True)
                    schedule = dict(max_optimizer_steps_per_fold=config.epochs * len(train) // config.batch_size)
                    checkpoint = fit(dict(schedule=schedule), arm_identity, config, model.to(device),
                                     criterion.to(device), train, device, folder)
                    entry = dict(source_ids=config.owod_evaluation['image_source_ids'],
                                 mixed_images=plan['expected_mixed_proxy_images'] if fold == plan['mixed_proxy_fold'] else 0)
                    score = score_fold(f'{fold}-{arm}', model.eval(), post, holdout, entry, config.owod_known_class_ids,
                                       config.owod_evaluation, device, dict(gate=plan['refill_gate']),
                                       select_native_representative_refill, folder,
                                       test_split=config.owod_evaluation['test_split'])
                    metrics = score['metrics']
                    row = dict(identity=arm_identity, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
                               metrics={name: {key: metrics[mode][key] for key in METRICS}
                                        for name, mode in (('native', 'native'), ('refill', 'candidate'))})
                    write_json(endpoint, row)
                results[arm] = row
                write_json(output / 'progress.json', report)
                del model, criterion, post
            report['paired'][fold] = paired_difference(results, plan['gate'])
        report.update(state='complete', passed=all(result['passed'] for result in report['paired'].values()))
        write_json(comparison, report)
        print(f'Completed sealed paired training: {comparison}, passed={report["passed"]}', flush=True)


if __name__ == '__main__':
    main()
