"""Score the archived G1-4c same-parent increments once on the locked holdout."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from models.ops.functions.ms_deform_attn_func import MSDA
from tools.owod.diagnose_learning import make_loader
from tools.owod.protocol import file_sha256, read_json, resolve_image_root
from tools.owod.run_m_task2_decoder_distill import EXTENSION_SHA, pin
from tools.owod.run_task2_masked_pair import CANDIDATE, FROZEN, measure, registered_cohort
from tools.owod.screening_data import verified_fit_path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()

    plan = read_json(verified_fit_path({'path': args.plan, 'sha256': args.plan_sha256}))
    original = read_json(verified_fit_path(plan['same_parent_plan']))
    if (original['roadmap_id'], original['protocol'], original['comparison_design'], original['formal'],
            original['author_test_evaluations']) != ('G1-4c', 'm-owodb', 'same_parent', False, 0):
        raise ValueError('Expected the archived same-parent G1-4c plan')
    if (plan['optimizer_updates'], plan['author_test_evaluations'], plan['expected_forwards']) != (0, 0, 768):
        raise ValueError('This replay allows two fixed increment checkpoints on 384 images')
    extension = Path(MSDA.__file__).resolve()
    if extension.parent != Path.cwd() or file_sha256(extension) != EXTENSION_SHA:
        raise ValueError('Use the verified CUDA extension in the shared repository root')

    cohort, holdout, _ = registered_cohort(original)
    panel = verified_fit_path(holdout)
    manifest_path = verified_fit_path(cohort['data_manifest'])
    manifest = read_json(manifest_path)
    previous = manifest['stages'][0]['classes']
    current = cohort['training_class_mask']['visible_current']
    endpoints = {}
    for arm in (FROZEN, CANDIDATE):
        phase = plan['increments'][arm]
        checkpoint = verified_fit_path(phase['checkpoint'])
        marker = verified_fit_path(phase['completion'])
        if checkpoint.parent != marker.parent or read_json(marker)['last_epoch'] != 9:
            raise ValueError(f'{arm} must be the fixed Task 2 increment endpoint')
        endpoints[arm] = dict(checkpoint=str(checkpoint), sha256=phase['checkpoint']['sha256'], epoch=9)
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]),
                                      'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(commit=commit, plan_sha256=args.plan_sha256, protocol='m-owodb', task=2, formal=False,
                    optimizer_updates=0, author_test_evaluations=0, holdout=holdout, endpoints=endpoints,
                    selection_view='native_representative_refill')

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    preflight = output / 'preflight.json'
    with FileLock(str(output / 'run.lock'), timeout=0):
        if args.preflight:
            pin(preflight, identity)
            return
        if read_json(preflight) != identity:
            raise ValueError('The replay differs from the CPU preflight')
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if (not gpu.startswith('GPU-') or ',' in gpu or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3090'):
            raise ValueError('Bind one verified idle RTX 3090 by UUID')
        dataset, loader = make_loader(resolve_image_root(manifest_path, manifest), panel, batch=1, workers=2)
        if len(dataset) != holdout['images'] or len(dataset) != 384:
            raise ValueError('Task 2 holdout loader lost images')
        specification = dict(manifest['evaluation'], test_split='sealed_m_task2_training_class_mask',
                             duplicate_test_entries=0,
                             image_source_ids=[row['owod_source_id'] for row in read_json(panel)['images']])
        rows = {}
        for arm, endpoint in endpoints.items():
            print(f'Evaluating archived {arm}/increment', flush=True)
            rows[arm] = measure(endpoint, loader, dataset, specification, previous, current)
            torch.cuda.empty_cache()
        delta = {}
        for view in rows[FROZEN]['views']:
            control = rows[FROZEN]['views'][view]['metrics']
            tested = rows[CANDIDATE]['views'][view]['metrics']
            delta[view] = {key: value - control[key] for key, value in tested.items()}
        pin(output / 'comparison.json', dict(identity, status='complete', forwards=2 * len(dataset),
                                             rows=rows, increment_delta=delta))


if __name__ == '__main__':
    main()
