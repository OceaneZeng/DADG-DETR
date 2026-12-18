"""Score the sealed M Task 1 panels with the original frozen round-eight pair."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset, set_seed
from tools.owod.diagnostics.probe_formal_top50_coverage import verified
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.diagnostics.run_m_task1_known_iou_quality import ARMS, PANELS, compare, evaluate_panel, model_fingerprint
from tools.owod.diagnostics.run_s_task1_fresh_reference import checked_cohort
from tools.owod.screening_data import subset, write_json


def panel_inputs(plan):
    inputs = plan['inputs']
    manifest_path = verified(inputs['manifest']).resolve()
    manifest, files = stage_files(manifest_path, 0)
    seal = read_json(verified(inputs['materialization']))
    original = read_json(verified(inputs['original_roster']))
    history = read_json(verified(inputs['exclusions']))
    digest = inputs['manifest']['sha256']
    if ((manifest['protocol'], manifest['schema_version'], manifest['evaluation']['ap_mode'])
            != ('m-owodb', 3, 'integral')
            or any(record['manifest_sha256'] != digest for record in (seal, original, history))
            or (seal['state'], seal['formal'], seal['model_forwards'], seal['optimizer_updates'])
            != ('complete', False, 0, 0)
            or seal['exclusion_sha256'] != inputs['exclusions']['sha256']
            or set(seal['roles']) != set(PANELS)):
        raise ValueError('Changed M Task 1 release or source seal')
    root = resolve_image_root(manifest_path, manifest)
    release = read_json(files['increment_train'])
    classes = manifest['stages'][0]['classes']
    fit = original['roles']['fit']
    seen_sources = set(manifest['evaluation']['image_source_ids']) | set(fit['source_ids'])
    seen_sources.update(source for sources in history['source_ids_by_role'].values() for source in sources)
    seen_hashes = set(fit['image_sha256'])
    panels = {}
    for name in PANELS:
        entry = seal['roles'][name]
        registered = plan['panels'][name]
        if ((entry['path'], entry['sha256']) != (registered['annotation']['path'], registered['annotation']['sha256'])
                or registered['sources'] != 384):
            raise ValueError(f'Changed registered annotation for {name}')
        path, payload = checked_cohort(entry, root, entry)
        sources, digests = set(entry['source_ids']), set(entry['image_sha256'])
        if len(sources) != 384 or len(digests) != 384 or sources & seen_sources or digests & seen_hashes:
            raise ValueError(f'Overlapping or incomplete {name}')
        released = subset(release, sources, classes)
        if any(payload[key] != released[key] for key in ('images', 'annotations')):
            raise ValueError(f'Changed released labels or image identities in {name}')
        ordinary_images = {category: set() for category in classes}
        for annotation in payload['annotations']:
            if (min(annotation['bbox'][2:]) > 0
                    and not any(annotation.get(flag) for flag in ('difficult', 'iscrowd', 'ignore'))):
                ordinary_images[annotation['category_id']].add(annotation['image_id'])
        counts = {str(category): len(images) for category, images in ordinary_images.items()}
        if (counts != entry['ordinary_image_count_by_class'] or min(counts.values()) < 12
                or min(counts.values()) != registered['minimum_ordinary_images']):
            raise ValueError(f'Changed released-class support in {name}')
        seen_sources.update(sources)
        seen_hashes.update(digests)
        panels[name] = path, entry
    return root, manifest, panels, fit


def frozen_arm(plan, arm, root, classes, fit):
    entry = plan['participants'][arm]
    args_pin, checkpoint_pin = entry['args'], entry['checkpoint']
    args = Namespace(**read_json(verified(args_pin)))
    endpoint = read_json(verified(entry['endpoint']))
    checkpoint = verified(checkpoint_pin)
    identity = dict(arm=arm, args_sha256=args_pin['sha256'], commit=entry['commit'],
                    initialization_sha256=entry['initialization_sha256'],
                    plan_sha256=plan['inputs']['original_fit_plan_sha256'])
    loaded = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if (entry['fit'] != {key: fit[key] for key in ('path', 'sha256')}
            or Path(args.train_ann).resolve() != Path(fit['path']).resolve()
            or endpoint['identity'] != identity or endpoint['checkpoint'] != checkpoint.name
            or endpoint['checkpoint_sha256'] != checkpoint_pin['sha256']
            or loaded['identity'] != identity or not loaded['diagnostic_only'] or loaded['rounds_done'] != 8
            or int(loaded['ema']['ema_update_count']) != entry['optimizer_updates'] or entry['optimizer_updates'] != 24576
            or [record['steps'] for record in loaded['records']] != list(range(3072, 24577, 3072))):
        raise ValueError(f'Changed registered training lineage for {arm}')
    if ((args.owod_protocol, args.owod_stage, args.owod_phase) != ('m-owodb', 0, 'increment')
            or args.owod_manifest_sha256 != plan['inputs']['manifest']['sha256']
            or args.owod_known_class_ids != classes or args.owod_current_class_ids != classes
            or args.owod_previous_class_ids or not args.owod_discovery
            or args.discovery_scoring != 'focal' or args.owod_max_detections != 50
            or bool(args.final_known_iou_quality) != (arm == 'iou_quality')):
        raise ValueError(f'Changed native M score settings for {arm}')
    args.device, args.coco_path = 'cpu', str(root)
    backbone = verified(plan['inputs']['backbone']).resolve()
    if Path(args.backbone_weights).resolve() != backbone:
        raise ValueError(f'Changed DINO initialization source for {arm}')
    args.backbone_weights = str(backbone)
    set_seed(args.seed)
    model, _, processors = build(args)
    model.load_state_dict(loaded['model'], strict=True)
    post = processors['bbox']
    if model.known_ids != classes or post.known_ids != classes or post.max_detections != 50 or post.scoring != 'focal':
        raise ValueError(f'Unexpected native focal Top-50 for {arm}')
    return model.eval(), post, args, identity


def main(*, source_commit=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--preflight-record', type=Path)
    parser.add_argument('--preflight-sha256')
    options = parser.parse_args()
    if bool(options.preflight_record) != bool(options.preflight_sha256):
        parser.error('Scoring requires the verified preflight record and its SHA-256')
    plan = read_json(verified(dict(path=options.plan, sha256=options.plan_sha256)))
    gate = plan['gate']
    if ((plan['protocol'], plan['task'], plan['formal'], plan['scope']) != ('m-owodb', 1, False, 'frozen_known_only')
            or set(plan['participants']) != set(ARMS) or set(plan['panels']) != set(PANELS)
            or (gate['known_ap50_gain'], gate['correct_geometry_max_loss']) != (.01, .01)
            or (plan['budget']['detector_forwards'], plan['budget']['optimizer_updates'],
                plan['budget']['rtx3090_count']) != (1536, 0, 1)):
        raise ValueError('Expected the fixed M Task 1 known-only replication')
    commit = source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    extension = Path(MSDA.__file__).resolve()
    if (commit != plan['source_commit'] or extension.parent != Path.cwd()
            or file_sha256(extension) != plan['inputs']['extension_sha256']):
        raise ValueError('Use the pinned evaluation source and repository sm_86 extension')
    device = torch.device('cpu' if options.preflight else 'cuda:0')
    if not options.preflight:
        receipt = read_json(verified(dict(path=options.preflight_record, sha256=options.preflight_sha256)))
        if ((receipt['state'], receipt['commit'], receipt['plan_sha256'], receipt['model_forwards'],
             receipt['optimizer_updates']) != ('complete', commit, options.plan_sha256, 0, 0)):
            raise ValueError('Scoring preflight disagrees with the fixed plan')
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one admitted RTX 3090 by UUID')

    options.output.mkdir(parents=True, exist_ok=True)
    output_path = options.output / ('preflight.json' if options.preflight else 'comparison.json')
    with FileLock(str(options.output / 'run.lock'), timeout=0):
        if output_path.exists():
            raise FileExistsError(output_path)
        root, manifest, panels, fit = panel_inputs(plan)
        classes = manifest['stages'][0]['classes']
        result = dict(state='complete', formal=False, protocol='m-owodb', task=1, commit=commit,
                      plan_sha256=options.plan_sha256, optimizer_updates=0, model_forwards=0,
                      unknown_labels_available=False, final_independent_qualification=False, arms={})
        panel_sizes = Counter()
        for arm in ARMS:
            model, post, args, identity = frozen_arm(plan, arm, root, classes, fit)
            report = dict(identity=identity, checkpoint=plan['participants'][arm]['checkpoint'],
                          model_sha256=model_fingerprint(model), panels={})
            if options.preflight:
                for name, (path, record) in panels.items():
                    dataset = build_calibration_dataset(root, path, lightweight=args.lightweight)
                    if dataset.ids != record['image_ids']:
                        raise ValueError(f'Changed evaluation loader ordering in {name}')
                    report['panels'][name] = dict(images=len(dataset), annotation_sha256=record['sha256'])
            else:
                preflight = receipt['arms'][arm]
                if any(report[key] != preflight[key] for key in ('identity', 'checkpoint', 'model_sha256')):
                    raise ValueError(f'Loaded model differs from preflight for {arm}')
                arm_dir = options.output / arm
                arm_dir.mkdir(exist_ok=True)
                model.to(device)
                for name, panel in panels.items():
                    report['panels'][name] = evaluate_panel(model, post, args, name, panel,
                                                            manifest['evaluation'], device, arm_dir)
                    panel_sizes[name] += panel[1]['images']
            result['arms'][arm] = report
            del model
        if options.preflight:
            if len({arm['model_sha256'] for arm in result['arms'].values()}) != len(ARMS):
                raise ValueError('The two fixed arms loaded the same model state')
        else:
            result['model_forwards'] = panel_sizes.total()
            if result['model_forwards'] != plan['budget']['detector_forwards']:
                raise ValueError('Changed fixed forward budget')
            result['panels'] = compare(plan, result['arms'], options.output)
            result['passed'] = all(row['passed'] for row in result['panels'].values())
            result['preflight_sha256'] = options.preflight_sha256
        write_json(output_path, result)


if __name__ == '__main__':
    main(source_commit=os.environ.get('TREE_DETR_DIAGNOSTIC_SHA'))
