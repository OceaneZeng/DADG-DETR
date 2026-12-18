"""G1-6-10r. Replicate a locked M Task 1 comparison on a second known split."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from main import load_local_checkpoint, main as train_detector
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnostics.audit_m_task1_assignment import replay
from tools.owod.diagnostics.audit_m_task1_known_admission import replay as replay_known
from tools.owod.gnn_calibration import build_calibration_dataset, load_detector
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.run_m_task1_clean_parent import preflight_arm, training_args
from tools.owod.diagnostics.run_m_task1_coverage_rank import compare, train
from tools.owod.diagnostics.run_m_task1_pseudo_bank_pair import smoke
from tools.owod.diagnostics.run_m_task1_unknown_rank import proposal_size_weights, rank_args
from tools.owod.diagnostics.run_s_task1_fresh_reference import pin_json
from tools.owod.screening_data import (
    merge_training, screening_files, select_images, source_ids, subset, write_json,
)
from tools.owod.strict_setting import configure_run
from tools.owod.diagnostics.validate_m_task1_independent_panels import PANELS, check_batch


CANDIDATE = 'level_alignment'
CONTROL = 'control'


def pin_split(path, data):
    # A Windows preparation and a Linux run must agree byte for byte.
    encoded = (json.dumps(data, indent=2, sort_keys=True) + '\n').encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f'Changed split file: {path}')
    else:
        temporary = path.with_suffix('.pending')
        temporary.write_bytes(encoded)
        temporary.replace(path)
    return file_sha256(path)


def make_screen(manifest_path, old_holdout, output):
    """Select the new validation from the old fit, before looking at any predictions."""
    manifest, first = stage_files(manifest_path, 0)
    _, second = stage_files(manifest_path, 1)
    source = read_json(first['increment_train'])
    classes = manifest['stages'][0]['classes']
    if manifest['protocol'] != 'm-owodb' or len(source['images']) != 16551 or len(classes) != 20:
        raise ValueError('Wrong released training source')
    old = source_ids(read_json(old_holdout))
    root = resolve_image_root(manifest_path, manifest)
    fingerprints = {im['owod_source_id']: file_sha256(root / im['file_name']) for im in source['images']}
    names = set(fingerprints)
    if len(names) != 16551 or len(old) != 1655 or not old < names:
        raise ValueError('Changed original holdout')
    hashes = Counter(fingerprints.values())
    aliases = Counter(map(alias, names))
    # Only compare author-test identities. A six-digit VOC ID can also
    # appear as a zero-padded COCO number for an unrelated image.
    test_names = set(map(alias, manifest['evaluation']['image_source_ids']))
    ambiguous = {k for k in names if (hashes[fingerprints[k]] > 1 or aliases[alias(k)] > 1
                                     or alias(k) in test_names)}
    held = select_images(source, 1655, classes, seed=43, excluded=old | ambiguous)
    fit = names - held
    if len(fit) != 14896 or held & old or {fingerprints[k] for k in fit} & {fingerprints[k] for k in held}:
        raise ValueError('Contaminated known holdout')
    train_data = subset(source, fit, classes)
    combined = merge_training([source, read_json(second['increment_train'])])
    val_data = subset(combined, held, classes)
    output.mkdir(parents=True, exist_ok=True)
    fit_file, known_file = 'task1-fit.json', 'task1-holdout.json'
    train_hash = pin_split(output / fit_file, train_data)
    known_hash = pin_split(output / known_file, val_data)
    stage = dict(files=dict(increment_train=fit_file, train=fit_file, full_val=known_file),
                 sha256=dict(increment_train=train_hash, train=train_hash, full_val=known_hash))
    screen = dict(kind='training_only_screen', paper_comparable=False, version=1, protocol='m-owodb',
                  parent_manifest_sha256=file_sha256(manifest_path), seed=43, training_seed=42,
                  heldout_source_ids=sorted(held), stages=[stage])
    path = output / 'screening.json'
    spec_hash = pin_split(path, screen)
    screening_files(manifest_path, path, 0)
    image_hash = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    return dict(fit=train_hash, known_holdout=known_hash, screening=spec_hash, image_sha256=image_hash,
                excluded_ambiguous=len(ambiguous), heldout_overlap=len(held & old))


def model_args(plan, output, arm, device):
    if arm == CANDIDATE:
        # Use the locked recipe builder. The run and checkpoint identities
        # still refer to this replication, including the new fit statistics.
        return rank_args(dict(plan, roadmap_id='G1-6-10'), output, device)
    args = training_args(plan, CONTROL, output, device)
    args.g1_6_bank = False
    return args


def locked_sources(plan):
    design = plan['design']
    prior = read_json(verified(design['original_plan']))
    validation = read_json(verified(design['validation_plan']))
    outcome = read_json(verified(design['validation_comparison']))
    seal = read_json(verified(plan['panel_seal']))
    original = read_json(verified(design['original_comparison']))
    matched = ('protocol', 'task', 'formal', 'author_test_evaluations', 'active_classes', 'instance_mode',
               'budget', 'manifest', 'extension_sha256', 'backbone', 'gates', 'fit_images', 'holdout_images',
               'coverage_rank', 'unknown_rank', 'matched_rank', 'proposal_gradient', 'level_alignment')
    if (any(prior[k] != plan[k] for k in matched)
            or prior['roadmap_id'] != 'G1-6-10' or validation['roadmap_id'] != 'G1-6-10v'
            or prior['fit'] != design['original_fit'] or prior['known_holdout'] != design['original_known_holdout']
            or prior['screening'] != design['original_screening']
            or validation['prior_plan'] != design['original_plan']
            or validation['seal_receipt'] != design['panel_seal'] or plan['panel_seal'] != design['panel_seal']
            or outcome['seal_sha256'] != plan['panel_seal']['sha256']
            or outcome['plan_sha256'] != design['validation_plan']['sha256']
            or original['plan_sha256'] != design['original_plan']['sha256']
            or not all(x['passed'] and all(x['checks'].values()) for x in (outcome, original))
            or original['torch_version'] != str(torch.__version__)
            or plan['extension_sha256'] != file_sha256(Path(MSDA.__file__))
            or set(seal['panels']) != set(PANELS)):
        raise ValueError('Changed recipe or validation evidence')
    return seal['panels']


def preflight(plan, output, identity, panels):
    manifest_path = verified(plan['manifest'])
    old = verified(plan['design']['original_known_holdout'])
    seal = make_screen(manifest_path, old, output / 'screen')
    if seal != plan['split_receipt']:
        raise ValueError('Local and remote split fingerprints differ')
    for k in ('fit', 'known_holdout', 'screening'):
        if seal[k] != plan[k]['sha256']:
            raise ValueError('Unpinned split')
        verified(plan[k])
    manifest, first = stage_files(manifest_path, 0)
    root = resolve_image_root(manifest_path, manifest)
    known_hashes = {file_sha256(root / im['file_name']) for im in read_json(verified(plan['known_holdout']))['images']}
    if len(known_hashes) != 1655 or any(file_sha256(root / im['file_name']) in known_hashes
                                       for im in read_json(first['full_val'])['images']):
        raise ValueError('Known holdout bytes overlap an author test image or another held-out sample')
    original_fit = source_ids(read_json(verified(plan['design']['original_fit'])))
    held = source_ids(read_json(verified(plan['known_holdout'])))
    if not held < original_fit:
        raise ValueError('New held-out images must come exclusively from the former fit')
    for record in panels.values():
        verified(record)
    pairs = [preflight_arm(plan, CONTROL, output, args=model_args(plan, output, arm, 'cpu'))
             for arm in (CANDIDATE, CONTROL)]
    if pairs[0] != pairs[1] or pairs[0]['model_sha256'] != plan['design']['original_model_fingerprint']:
        raise ValueError('Fresh initialization or split does not match the locked comparison')
    pin_json(output / 'preflight.json', dict(identity, screening=pairs[0], panels=panels, split=seal))
    print('Fresh known split and both DINO initializations verified', pairs[0], flush=True)


def train_control(plan, output, receipt):
    args = model_args(plan, output, CONTROL, 'cuda')
    folder = Path(args.output_dir)
    checkpoint = folder / 'checkpoint.pth'
    complete = folder / 'training_complete.json'
    args.g1_6_identity = dict(commit=receipt['commit'], plan_sha256=receipt['plan_sha256'],
                             torch_version=receipt['torch_version'], arm=CONTROL, screening=receipt['screening'])
    if checkpoint.is_file():
        saved = load_local_checkpoint(checkpoint)
        if getattr(saved['args'], 'g1_6_identity', None) != args.g1_6_identity:
            raise ValueError('Wrong control checkpoint for this run')
        del saved
        args.resume = str(checkpoint)
    if not complete.is_file():
        print('G1-6-10r training control, bank disabled', flush=True)
        train_detector(args)
    if read_json(complete)['last_epoch'] != 9 or not checkpoint.is_file():
        raise ValueError('Control did not complete its tenth epoch')
    with (folder / 'metrics.jsonl').open() as stream:
        metrics = [json.loads(line) for line in stream]
    if [m['epoch'] for m in metrics] != list(range(10)):
        raise ValueError('Incomplete control metrics')
    return checkpoint, dict(known_ap50=metrics[-1]['test_owod_known_ap50'])


def evaluate(plan, output, receipt, arm, checkpoint, training):
    directory = output / arm
    args = training_args(plan, CONTROL, output, 'cuda')
    configure_run(args)
    if (args.batch_size, args.num_queries, args.owod_max_detections, args.owod_evaluation['iou_threshold'],
            args.owod_evaluation['ap_mode']) != (2, 100, 50, .5, 'integral'):
        raise ValueError('Changed evaluator')
    model, _ = load_detector(args, checkpoint, torch.device('cuda'))
    model.eval()
    selector = model.detr.transformer.instance_proposals
    if selector.rank_within_level or selector.match_encoder_counts or selector.shortlist_multiplier != 12:
        raise ValueError('Changed native proposal selection')
    data = build_calibration_dataset(Path(args.owod_image_root), verified(plan['known_holdout']), args.lightweight)
    known, assignments = replay_known(arm, model, args, data, None)
    ap = known['actual']['known_ap50']
    if not math.isfinite(ap) or not math.isfinite(training['known_ap50']) or len(data) != 1655:
        raise ValueError('Invalid known endpoint')
    write_json(directory / 'known-admission.json', known)
    write_json(directory / 'known-assignments.json', assignments)
    metrics = {}
    for label, panel in receipt['panels'].items():
        coverage = {}
        metrics[label], rows = replay(model, args, label, panel, arm, None, coverage_trace=coverage,
                                      observe_batch=check_batch)
        if len(rows) != metrics[label]['unknown_gt']:
            raise ValueError('Missing proxy targets')
        write_json(directory / f'{label}-coverage.json', coverage)
        write_json(directory / f'{label}-assignments.json', rows)
    identity = dict(plan_sha256=receipt['plan_sha256'], arm=arm, checkpoint_sha256=file_sha256(checkpoint))
    record = dict(identity=identity, batch_size=2, known_ap50=ap, known=known['actual'], training=training,
                  panels=metrics)
    pin_json(directory / 'endpoint.json', record)
    print(f'{arm} terminal Known AP50 {ap:.6f}', flush=True)
    return record


def control_dispatch(cli, output, plan, commit):
    """Validate a separately pinned device for the as-yet untrained control."""
    path = output / 'control-dispatch.json'
    if not cli.control_dispatch_sha256:
        if path.exists() or commit != plan['commit'] or os.environ.get('CUDA_VISIBLE_DEVICES') != plan['gpu_uuid']:
            raise ValueError('Changed original source or device')
        return None
    if cli.arm != CONTROL or cli.preflight:
        raise ValueError('A dispatch amendment can only run the control')
    dispatch = read_json(verified(dict(path=path, sha256=cli.control_dispatch_sha256)))
    amendment = read_json(verified(dispatch['roadmap']))
    task, = (task for task in amendment['ordered_tasks'] if task.get('run_id') == plan['run_id'])
    policy = task['execution_addendum']
    if (dispatch['run_id'] != plan['run_id'] or dispatch['arm'] != CONTROL
            or dispatch['plan_sha256'] != cli.plan_sha256 or dispatch['commit'] != commit
            or dispatch['preflight_sha256'] != file_sha256(output / 'preflight.json')
            or dispatch['candidate_endpoint_sha256'] != file_sha256(output / CANDIDATE / 'endpoint.json')
            or policy['evidence']['candidate_plan_sha256'] != cli.plan_sha256
            or policy['evidence']['candidate_commit'] != plan['commit']
            or policy['evidence']['candidate_uuid'] != plan['gpu_uuid']
            or task['design'] != plan['design'] or dispatch['gpu_uuid'] not in policy['allowed_in_order']
            or dispatch['gpu_uuid'] != os.environ.get('CUDA_VISIBLE_DEVICES')
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
        raise ValueError('Changed control dispatch, candidate or hardware')
    return dispatch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--control-dispatch-sha256')
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--arm', choices=(CANDIDATE, CONTROL))
    cli = parser.parse_args()
    plan = read_json(verified(dict(path=cli.plan, sha256=cli.plan_sha256)))
    output = cli.output.resolve()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (plan['run_id'] != output.name or plan['roadmap_id'] != 'G1-6-10r'
            or (plan['protocol'], plan['task'], plan['formal'], plan['author_test_evaluations'],
                plan['instance_mode']) != ('m-owodb', 1, False, 0, 'matched')
            or plan['budget'] != dict(batch=2, epochs=10, seed=42, steps_per_arm=74480)):
        raise ValueError('Changed run, protocol or training budget')
    identity = dict(commit=plan['commit'], plan_sha256=cli.plan_sha256, torch_version=str(torch.__version__))
    with FileLock(str(output / 'screen.lock'), timeout=0):
        if (output / 'comparison.json').exists():
            raise ValueError('Refusing to repeat a completed comparison')
        dispatch = control_dispatch(cli, output, plan, commit)
        panels = locked_sources(plan)
        if cli.preflight:
            preflight(plan, output, identity, panels)
            return
        receipt = read_json(output / 'preflight.json')
        if (any(receipt[k] != v for k, v in identity.items()) or receipt['panels'] != panels
                or receipt['split'] != plan['split_receipt']):
            raise ValueError('Changed proof of initialization or validation inputs')
        root = resolve_image_root(verified(plan['manifest']), read_json(Path(plan['manifest']['path'])))
        for label, spec in panels.items():
            hashes = {im['owod_source_id']: file_sha256(root / im['file_name'])
                      for im in read_json(verified(spec))['images']}
            if len(hashes) != PANELS[label] or hashes != spec['image_sha256']:
                raise ValueError('Changed fixed proxy images')
        if cli.arm == CANDIDATE:
            if (output / CANDIDATE / 'endpoint.json').exists():
                raise ValueError('Candidate already complete')
            smoke()
            ckpt, stats = train(plan, output, receipt, args=model_args(plan, output, CANDIDATE, 'cuda'))
            evaluate(plan, output, receipt, CANDIDATE, ckpt, stats)
            return
        candidate = read_json(output / CANDIDATE / 'endpoint.json')
        key = candidate['identity']
        if (key['arm'] != CANDIDATE or key['plan_sha256'] != cli.plan_sha256
                or key['checkpoint_sha256'] != file_sha256(output / CANDIDATE / 'increment' / 'checkpoint.pth')):
            raise ValueError('Candidate does not belong to this pair')
        gpu_uuid = plan['gpu_uuid']
        if dispatch:
            gpu_uuid = dispatch['gpu_uuid']
            identity = dict(commit=commit, plan_sha256=cli.control_dispatch_sha256,
                            torch_version=receipt['torch_version'], candidate_commit=plan['commit'],
                            candidate_plan_sha256=cli.plan_sha256, candidate_gpu_uuid=plan['gpu_uuid'])
            receipt = {**receipt, **identity}
            pin_json(output / 'control-receipt.json', dict(identity, gpu_uuid=gpu_uuid))
        smoke()
        ckpt, stats = train_control(plan, output, receipt)
        control = evaluate(plan, output, receipt, CONTROL, ckpt, stats)
        result = compare(control, candidate, plan['gates'])
        write_json(output / 'comparison.json', dict(
            identity, run_id=plan['run_id'], protocol='m-owodb', task=1, formal=False,
            author_test_evaluations=0, gpu_uuid=gpu_uuid, arm_endpoint_round=10,
            control=control, level_alignment=candidate, **result))
        print('G1-6-10r fixed endpoint', result['checks'], result['deltas'], flush=True)


if __name__ == '__main__':
    main()
