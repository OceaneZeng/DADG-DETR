"""Compare representative-preserving unknown refill on the frozen independent M Task 1 folds."""

from argparse import ArgumentParser, Namespace
import os
from pathlib import Path

from filelock import FileLock
import torch

from models.graph_local.discovery import build
from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.gnn_calibration import build_calibration_dataset
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.diagnostics.replay_s_task1_mixed_locked_unknown import score_fold, select_native_representative_refill
from tools.owod.screening_data import write_json


def run(plan, options, device):
    manifest = checked(**plan['manifest'])
    if (manifest['protocol'], manifest['schema_version'], manifest['evaluation']['ap_mode']) != ('m-owodb', 3, 'integral'):
        raise ValueError('Use the pinned M Task 1 author training release and integral VOC AP')
    root = resolve_image_root(Path(plan['manifest']['path']).resolve(), manifest)
    author = set(map(alias, manifest['evaluation']['image_source_ids']))
    training = set(manifest['splits']['t1_train'])
    released = set(manifest['stages'][0]['classes'])
    reports = {}
    for fold, entry in plan['folds'].items():
        visible = plan['masks'][fold]
        payload = checked(**entry['holdout'])
        sources = [image['owod_source_id'] for image in payload['images']]
        aliases = set(map(alias, sources))
        if (len(sources) != entry['images'] or len(aliases) != len(sources) or aliases & author
                or not set(sources) <= training or {ann['category_id'] for ann in payload['annotations']} != released):
            raise ValueError(f'Changed independent M Task 1 holdout {fold}')
        author.update(aliases)
        args = Namespace(**checked(**entry['settings']))
        if (args.owod_known_class_ids != visible or args.owod_current_class_ids != visible
                or args.owod_previous_class_ids or args.owod_manifest_sha256 != plan['manifest']['sha256']
                or (args.owod_protocol, args.owod_stage, args.owod_phase, args.owod_max_detections)
                != ('m-owodb', 0, 'increment', 50)):
            raise ValueError(f'Changed archived native score settings on {fold}')
        dataset = build_calibration_dataset(root, Path(entry['holdout']['path']), lightweight=args.lightweight)
        checkpoint = Path(entry['checkpoint']['path'])
        if file_sha256(checkpoint) != entry['checkpoint']['sha256']:
            raise ValueError(f'Changed frozen round-eight control on {fold}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if (not state['diagnostic_only'] or state['rounds_done'] != 8 or state['identity'] != entry['identity']
                or state['identity']['arm'] != 'control' or state['identity']['fold'] != fold):
            raise ValueError(f'Unexpected diagnostic checkpoint lineage on {fold}')
        args.device = str(device)
        args.backbone_weights = str(Path(args.backbone_weights).resolve())
        model, _, processors = build(args)
        model.load_state_dict(state['model'], strict=True)
        post = processors['bbox']
        if model.known_ids != visible or post.known_ids != visible or post.max_detections != 50 or post.scoring != 'focal':
            raise ValueError(f'Unexpected native focal Top-50 on {fold}')
        del state
        mixed = 0
        for image in dataset.ids:
            cats = {ann['category_id'] for ann in dataset.coco.imgToAnns[image] if ordinary(ann)}
            mixed += bool(cats.intersection(visible) and cats.difference(visible))
        if mixed != entry['mixed_images']:
            raise ValueError(f'Changed sealed mixed-source count on {fold}')
        if options.preflight:
            reports[fold] = dict(images=len(dataset), mixed_images=mixed, checkpoint=entry['checkpoint'])
        else:
            reports[fold] = score_fold(fold, model.eval().to(device), post, dataset,
                                       dict(source_ids=sources, mixed_images=mixed), visible,
                                       manifest['evaluation'], device, plan, select_native_representative_refill,
                                       options.output, test_split='sealed_m_task1_mixed_training_source')
        del model
        print(f'Finished {fold}', flush=True)
    return reports


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    options = parser.parse_args()
    plan = checked(options.plan, options.plan_sha256)
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], plan['selection_rule'])
            != ('m-owodb', 1, False, 'native_representative_refill')
            or (budget['model_forwards'], budget['optimizer_updates']) != (768, 0)
            or set(plan['folds']) != {'visible_even', 'visible_odd'}
            or any(entry['images'] != 384 for entry in plan['folds'].values())):
        raise ValueError('Expected the fixed independent M Task 1 replay')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != plan['extension_sha256']:
        raise ValueError('Use the pinned sm_86 extension at the repository root')
    device = torch.device('cpu' if options.preflight else 'cuda:0')
    if not options.preflight:
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not uuid.startswith('GPU-') or ',' in uuid or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind the admitted RTX 3090 by UUID')
    options.output.mkdir(parents=True, exist_ok=True)
    name = 'preflight.json' if options.preflight else 'comparison.json'
    with FileLock(str(options.output / 'run.lock'), timeout=0):
        if (options.output / name).exists():
            raise FileExistsError(options.output / name)
        reports = run(plan, options, device)
        result = dict(state='complete', formal=False, protocol='m-owodb', task=1, folds=reports,
                      plan_sha256=options.plan_sha256, model_forwards=0 if options.preflight else 768,
                      optimizer_updates=0, selection_rule=plan['selection_rule'])
        if not options.preflight:
            result['passed'] = all(row['passed'] for row in reports.values())
        write_json(options.output / name, result)


if __name__ == '__main__':
    main()
