"""Compare Task 1 novelty supervision on two sealed S-OWODB training-source folds."""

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
from tools.owod.diagnostics.run_s_task1_fresh_reference import fit, get_inputs, pin_json
from tools.owod.screening_data import write_json


FOLDS = ('visible_even', 'visible_odd')
ARMS = ('control', 'novelty_only')
TREATMENTS = {
    'control': {'ambiguous_objectness_weight': 1., 'duplicate_novelty_iou': None},
    'novelty_only': {'ambiguous_objectness_weight': 1., 'duplicate_novelty_iou': .5},
}


def build_arm(args, treatment, folder, seed):
    config = Namespace(**{**vars(args), 'device': 'cpu', 'seed': seed, 'output_dir': str(folder),
                          'discovery_ambiguous_objectness_weight': treatment['ambiguous_objectness_weight'],
                          'discovery_duplicate_novelty_iou': treatment['duplicate_novelty_iou']})
    pin_json(folder / 'args.json', vars(config))
    set_seed(config.seed)
    model, criterion, posts = build(config)
    post = posts['bbox']
    known = config.owod_known_class_ids
    if (not model.known_ids == criterion.known_ids == criterion.base.active_class_ids == post.known_ids == known
            or post.max_detections != 50 or post.scoring != 'focal'
            or config.owod_evaluation['ap_mode'] != 'voc2007_11point'):
        raise ValueError('Model, criterion or fixed Top-50 readout differs from the sealed fold')
    identity = dict(model_sha256=model_fingerprint(model), args_sha256=file_sha256(folder / 'args.json'))
    return config, model, criterion, post, identity


def paired_result(results, gate):
    control, candidate = (results[arm]['metrics']['native_representative_refill'] for arm in ARMS)
    if not control['unknown_gt'] or control['unknown_gt'] != candidate['unknown_gt']:
        raise ValueError('The paired endpoints must have identical nonempty hidden-class support')
    delta = {key: candidate[key] - control[key] for key in METRICS if key != 'unknown_gt'}
    checks = dict(control_known_ap50=control['known_ap50'] >= gate['control_known_ap50_min'],
                  known_ap50=100 * delta['known_ap50'] >= gate['known_ap50_min_pp'],
                  u_recall=100 * delta['u_recall'] >= gate['u_recall_min_pp'],
                  unknown_precision=100 * delta['unknown_precision'] >= gate['unknown_precision_min_pp'],
                  a_ose=delta['a_ose'] < 0)
    return dict(deltas=delta, checks=checks, passed=all(checks.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    if ((plan['roadmap_id'], plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'])
            != ('G1-3a', 's-owodb', 1, False, 0) or tuple(plan['folds']) != FOLDS
            or plan['arms'] != TREATMENTS or plan['seed'] != 42
            or plan['gate']['primary_selection_view'] != 'native_representative_refill'):
        raise ValueError('Unexpected G1-3a protocol, fold, treatment or reporting view')
    extension = verified(dict(path=MSDA.__file__, sha256=plan['server_inputs']['extension_sha256']))
    if extension.resolve().parent != Path.cwd():
        raise ValueError('Use the verified extension at the shared repository root')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cli.preflight and (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                              or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Bind one verified idle RTX 3090 by UUID')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=cli.plan_sha256, extension_sha256=file_sha256(extension),
                    torch_version=str(torch.__version__), protocol='s-owodb', task=1,
                    formal=False, author_test_evaluations=0)
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    preflight = output / 'preflight.json'
    comparison = output / 'comparison.json'

    with FileLock(str(output / 'run.lock'), timeout=0):
        if comparison.exists():
            raise FileExistsError(comparison)
        inputs = {fold: get_inputs(plan, fold, output / fold / 'inputs') for fold in FOLDS}
        if cli.preflight:
            receipts = {}
            for fold, (args, train, data) in inputs.items():
                arms = {}
                for arm in ARMS:
                    _, model, criterion, post, arms[arm] = build_arm(args, TREATMENTS[arm], output / fold / arm,
                                                                   plan['seed'])
                    del model, criterion, post
                if arms['control']['model_sha256'] != arms['novelty_only']['model_sha256']:
                    raise ValueError(f'Initial weights differ within the {fold} pair')
                receipts[fold] = dict(arms=arms, train_images=len(train), holdout_images=len(data),
                                      holdout_sha256=file_sha256(Path(args.val_ann)))
            pin_json(preflight, dict(**identity, folds=receipts))
            return

        pinned = read_json(preflight)
        if any(pinned.get(key) != value for key, value in identity.items()):
            raise ValueError('The source or inputs have changed since CPU preflight')
        device = torch.device('cuda:0')
        report = dict(**identity, state='running', folds={}, paired={}, gate=plan['gate'])
        for fold, (args, train, data) in inputs.items():
            receipt = pinned['folds'][fold]
            if receipt['holdout_sha256'] != file_sha256(Path(args.val_ann)):
                raise ValueError(f'The sealed {fold} holdout changed')
            visible_ids = set(args.owod_known_class_ids)
            mixed_images = 0
            for annotations in data.coco.imgToAnns.values():
                class_ids = {annotation['category_id'] for annotation in annotations}
                mixed_images += bool(class_ids & visible_ids and class_ids - visible_ids)
            entry = dict(source_ids=args.owod_evaluation['image_source_ids'], mixed_images=mixed_images)
            results = report['folds'][fold] = {}
            for arm in ARMS:
                folder = output / fold / arm
                config, model, criterion, post, initial = build_arm(args, TREATMENTS[arm], folder, plan['seed'])
                if initial != receipt['arms'][arm]:
                    raise ValueError(f'Changed initialization for {fold}/{arm}')
                arm_identity = dict(**identity, fold=fold, arm=arm, initialization=initial)
                endpoint = folder / 'endpoint.json'
                if endpoint.exists():
                    row = read_json(endpoint)
                    if (row['identity'] != arm_identity
                            or file_sha256(folder / row['checkpoint']) != row['checkpoint_sha256']):
                        raise ValueError(f'Changed endpoint for {fold}/{arm}')
                else:
                    print(f'Training {fold}/{arm}', flush=True)
                    checkpoint = fit(plan, arm_identity, config, model.to(device), criterion.to(device), train,
                                     device, folder)
                    score = score_fold(f'{fold}-{arm}', model.eval(), post, data, entry, config.owod_known_class_ids,
                                       config.owod_evaluation, device, dict(gate=plan['refill_gate']),
                                       select_native_representative_refill, folder,
                                       test_split=config.owod_evaluation['test_split'])
                    metrics = {view: {key: score['metrics'][mode][key] for key in METRICS}
                               for view, mode in (('native', 'native'), ('native_representative_refill', 'candidate'))}
                    row = dict(identity=arm_identity, checkpoint=checkpoint.name, mixed_images=mixed_images,
                               checkpoint_sha256=file_sha256(checkpoint), metrics=metrics)
                    write_json(endpoint, row)
                results[arm] = row
                del model, criterion, post
                write_json(output / 'progress.json', report)
                if arm == 'control' and row['metrics']['native']['known_ap50'] < plan['gate']['control_known_ap50_min']:
                    report.update(state='stopped_control_admission', passed=False, stopped_fold=fold)
                    write_json(comparison, report)
                    return
            report['paired'][fold] = paired_result(results, plan['gate'])
        report.update(state='complete', passed=all(result['passed'] for result in report['paired'].values()))
        write_json(comparison, report)


if __name__ == '__main__':
    main()
