"""Run the single-arm novelty ablation against an archived G0-3 fold."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.replay_m_task1_iou_quality_refill import METRICS
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.diagnostics.run_m_task1_masked_iou_quality import inputs_for
from tools.owod.diagnostics.run_m_task1_objectness_novelty import build_arm
from tools.owod.diagnostics.run_s_task1_fresh_reference import fit, pin_json
from tools.owod.screening_data import write_json


FOLDS = ('visible_even', 'visible_odd')
ARM = 'novelty_only'
TREATMENT = {'ambiguous_objectness_weight': 1., 'duplicate_novelty_iou': .5}


def comparison(references, endpoint, gate):
    modes = {}
    for mode in ('native', 'refill'):
        control, joint = (references[arm]['metrics'][mode] for arm in ('control', 'joint'))
        candidate = endpoint['metrics'][mode]
        if not candidate['unknown_gt'] or not control['unknown_gt'] == joint['unknown_gt'] == candidate['unknown_gt']:
            raise ValueError('The paired endpoints must have identical nonempty unknown support')
        drop = control['a_ose'] - joint['a_ose']
        if drop <= 0:
            raise ValueError('The archived joint arm must provide a positive A-OSE reduction')
        modes[mode] = dict(control=control, joint=joint, novelty_only=candidate,
                           deltas={key: candidate[key] - control[key] for key in METRICS if key != 'unknown_gt'},
                           aose_reduction_retained=(control['a_ose'] - candidate['a_ose']) / drop)
    if 'aose_relative_max' in gate:
        checks = {}
        for mode, values in modes.items():
            deltas = values['deltas']
            checks[mode] = dict(
                a_ose=deltas['a_ose'] <= gate['aose_relative_max'] * values['control']['a_ose'],
                known_ap50=100 * deltas['known_ap50'] >= gate['known_ap50_min_pp'],
                unknown_precision=100 * deltas['unknown_precision'] >= gate['unknown_precision_min_pp'],
                u_recall=100 * deltas['u_recall'] >= gate['u_recall_min_pp'],
            )
        return dict(metrics=modes, checks=checks, gate=gate, passed=all(all(row.values()) for row in checks.values()))
    refill = modes['refill']
    deltas = refill['deltas']
    checks = dict(a_ose=refill['aose_reduction_retained'] >= gate['aose_reduction_retained_min'],
                  known_ap50=100 * deltas['known_ap50'] >= gate['known_ap50_min_pp'],
                  unknown_precision=deltas['unknown_precision'] >= 0,
                  u_recall=deltas['u_recall'] >= 0)
    return dict(metrics=modes, checks=checks, gate=gate, passed=all(checks.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    original = read_json(verified(plan['original_plan']))
    archived = read_json(verified(plan['original_comparison']))
    budget = original['budget']
    fold = plan['fold']
    if (fold not in FOLDS or (plan['arm'], plan['treatment']) != (ARM, TREATMENT)
            or (original['protocol'], original['task'], original['formal'], original['author_test_evaluations'])
            != ('m-owodb', 1, False, 0)
            or archived['plan_sha256'] != plan['original_plan']['sha256'] or archived['state'] != 'complete'
            or (budget['rounds_per_arm'], budget['steps_per_round'], budget['effective_batch']) != (16, 1024, 2)
            or original['inference']['rule'] != 'native_representative_refill'
            or original['arms']['control'] != {'ambiguous_objectness_weight': 1., 'duplicate_novelty_iou': None}
            or original['arms']['joint'] != {'ambiguous_objectness_weight': .15, 'duplicate_novelty_iou': .5}):
        raise ValueError('The novelty ablation or original diagnostic changed')
    references = {arm: read_json(verified(plan['reference_endpoints'][arm])) for arm in ('control', 'joint')}
    if references != archived['folds'][fold]:
        raise ValueError('The original endpoints disagree with the archived paired result')
    reference = references['control']['identity']
    extension = verified(dict(path=MSDA.__file__, sha256=original['extension_sha256']))
    gpu = plan['resources']['gpu_uuid']
    if (extension.resolve().parent != Path.cwd() or str(torch.__version__) != reference['torch_version']
            or (not cli.preflight and (os.environ.get('CUDA_VISIBLE_DEVICES') != gpu or torch.cuda.device_count() != 1
                                       or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'))):
        raise ValueError('Use the pinned CUDA extension, Torch version and verified device')
    source = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    output = cli.output.resolve()
    folder = output / fold / ARM
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=0):
        report_path = output / 'comparison.json'
        if report_path.is_file():
            raise FileExistsError(report_path)
        args, train, holdout = inputs_for(original, output)[fold]
        control_args = read_json(verified(dict(path=plan['control_args'], sha256=reference['initialization']['args_sha256'])))
        config, model, criterion, post, initial = build_arm(args, TREATMENT, folder)
        expected = dict(control_args, output_dir=str(folder), val_ann=config.val_ann, discovery_duplicate_novelty_iou=.5)
        if (read_json(folder / 'args.json') != expected or len(holdout) != budget['endpoint_images_per_arm']
                or file_sha256(Path(control_args['val_ann'])) != file_sha256(Path(config.val_ann))
                or any(initial[key] != reference['initialization'][key] for key in ('model_sha256', 'trainable_parameters'))):
            raise ValueError('The effective ablation differs from the archived control beyond the novelty setting')
        identity = dict(reference, arm=ARM, commit=commit, gpu=gpu, plan_sha256=cli.plan_sha256, initialization=initial)
        preflight = output / 'preflight.json'
        if cli.preflight:
            pin_json(preflight, identity)
            print(f'Verified sealed {fold} inputs and matched DINO initialization', flush=True)
            return
        if read_json(preflight) != identity:
            raise ValueError('The training setup changed after preflight')

        endpoint_path = folder / 'endpoint.json'
        if endpoint_path.is_file():
            endpoint = read_json(endpoint_path)
            if endpoint['identity'] != identity or file_sha256(folder / endpoint['checkpoint']) != endpoint['checkpoint_sha256']:
                raise ValueError('The saved endpoint is incompatible with the pinned run')
        else:
            print(f'Training {fold}/{ARM} for {config.epochs} rounds', flush=True)
            device = torch.device('cuda:0')
            schedule = dict(max_optimizer_steps_per_fold=budget['rounds_per_arm'] * budget['steps_per_round'])
            checkpoint = fit(dict(schedule=schedule), identity, config, model.to(device), criterion.to(device),
                             train, device, folder)
            entry = dict(source_ids=config.owod_evaluation['image_source_ids'], mixed_images=original['expected_mixed_proxy_images'])
            score = score_fold(f'{fold}-{ARM}', model.eval(), post, holdout, entry, config.owod_known_class_ids,
                               config.owod_evaluation, device, dict(gate=original['refill_gate']),
                               select_native_representative_refill, folder, test_split=config.owod_evaluation['test_split'])
            endpoint = dict(identity=identity, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
                            metrics={name: {key: score['metrics'][mode][key] for key in METRICS}
                                     for name, mode in (('native', 'native'), ('refill', 'candidate'))})
            write_json(endpoint_path, endpoint)
        result = comparison(references, endpoint, plan['gate'])
        write_json(report_path, dict(identity, state='complete', endpoint=endpoint, **result))
        print(f'Completed {fold}/{ARM}: {report_path}, passed={result["passed"]}', flush=True)


if __name__ == '__main__':
    main()
