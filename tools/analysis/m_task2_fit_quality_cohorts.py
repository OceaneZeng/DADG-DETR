"""Seal fit-only M Task 2 sources for encoder quality calibration attribution."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from tools.analysis.m_task2_size_capacity import box_size
from tools.owod.diagnostics.prepare_m_task2_score_holdout import alias, ordinary, protected_files, signature
from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256, resolve_image_root
from tools.owod.screening_data import write_json


def select_cohorts(fit, root, by_size, excluded, sample):
    support, annotations = Counter(), defaultdict(list)
    for row in fit['annotations']:
        annotations[row['image_id']].append(row)
        if ordinary(row) and box_size(row) != 'small':
            support[row['image_id']] += 1
    candidates = [image for image in fit['images'] if support[image['id']]
                  and alias(image['owod_source_id']) not in excluded]
    seen, digests, used = set(excluded), set(), set()
    result = {}
    for index in range(sample['cohorts']):
        panel = f'fit-{chr(ord("a") + index)}'
        ranked = sorted(candidates, key=lambda image: sha256(
            f'{sample["seed"]}/{panel}/{image["owod_source_id"]}'.encode()).digest())
        images, fingerprints, targets = [], {}, 0
        for image in ranked:
            if (targets >= sample['minimum_ordinary_medium_large_targets_per_cohort']
                    or len(images) >= sample['maximum_images_per_cohort']):
                break
            source = image['owod_source_id']
            normalized = alias(source)
            if normalized in seen:
                continue
            seen.add(normalized)
            file = root / image['file_name']
            digests.update(file_sha256(path) for path in by_size.pop(file.stat().st_size, []))
            digest = file_sha256(file)
            if digest in digests or digest in used:
                continue
            used.add(digest)
            images.append(image)
            fingerprints[source] = digest
            targets += support[image['id']]
        rows = sorted((row for image in images for row in annotations[image['id']]), key=lambda row: row['id'])
        result[panel] = (images, rows, fingerprints, targets)
    return result


def materialize(plan, inputs, output):
    scoring = checked(**plan['control_scoring_plan'])
    training = checked(**inputs['training_receipt'])
    manifest_ref = scoring['data_manifest']
    manifest = checked(**manifest_ref)
    if ((manifest['schema_version'], manifest['protocol']) != (3, 'm-owodb')
            or training['plan_sha256'] != plan['control_scoring_plan']['sha256']
            or training['endpoints']['increment'] != plan['checkpoint']
            or training['formal'] or training['heldout_evaluations'] or training['author_test_evaluations']):
        raise ValueError('Changed pinned M fit-only endpoint or release')
    path = Path(manifest_ref['path']).resolve()
    root = resolve_image_root(path, manifest)
    fit_ref = scoring['fit_inputs']['increment']
    fit = checked(fit_ref['path'], fit_ref['sha256'])
    stage = manifest['stages'][1]
    release = checked(path.parent / stage['files']['increment_train'], stage['sha256']['increment_train'])
    current = set(stage['classes'])
    official = {image['owod_source_id']: image for image in release['images']}
    fit_sources = {image['owod_source_id'] for image in fit['images']}
    if (len(fit_sources) != fit_ref['images'] or len(fit['images']) != fit_ref['images']
            or len({image['id'] for image in fit['images']}) != fit_ref['images']
            or not fit_sources <= official.keys() or not fit_sources <= set(manifest['splits']['t2_train'])
            or any(image != official[image['owod_source_id']] for image in fit['images'])):
        raise ValueError('Fit cohort image identities differ from the author Task 2 increment release')
    ids = {image['id'] for image in fit['images']}
    release_rows = defaultdict(Counter)
    fit_rows = defaultdict(Counter)
    for payload, result in ((release, release_rows), (fit, fit_rows)):
        for ann in payload['annotations']:
            if ann['image_id'] in ids and ann['category_id'] in current:
                key = ann['image_id']
                result[key].update(signature([ann], current))
    if fit_rows != release_rows or {row['category_id'] for row in fit['annotations']} != current:
        raise ValueError('Fit Current annotations differ from the official release')

    test = checked(path.parent / stage['files']['full_val'], stage['sha256']['full_val'])
    if {item['owod_source_id'] for item in test['images']} != set(manifest['evaluation']['image_source_ids']):
        raise ValueError('Changed author test identities')
    protected = {'author_test': [(image['owod_source_id'], root / image['file_name']) for image in test['images']]}
    for role, ref in inputs['sealed_evaluation_roles'].items():
        panel = checked(**ref)
        protected[role] = [(image['owod_source_id'], root / image['file_name']) for image in panel['images']]
    by_size, missing = protected_files(root, Path(inputs['coco_root']), protected, {})
    if missing:
        raise ValueError(f'Unresolved protected image sources: {missing}')
    excluded = {alias(source) for rows in protected.values() for source, _ in rows}
    panels = select_cohorts(fit, root, by_size, excluded, plan['sample'])
    selected = {tag: dict(images=len(items), ordinary_medium_large_targets=targets)
                for tag, (items, _, _, targets) in panels.items()}
    evidence = dict(fit_sha256=fit_ref['sha256'], fit_sources=len(fit_sources),
                    excluded_roles={tag: len(rows) for tag, rows in protected.items()}, panels=selected)
    if any(row['ordinary_medium_large_targets'] < plan['sample']['minimum_ordinary_medium_large_targets_per_cohort']
           for row in selected.values()):
        return dict(evidence, state='blocked', reason='insufficient_fit_only_current_support')
    for tag, (images, anns, fingerprints, _) in panels.items():
        path = output.parent / f'{tag}.json'
        categories = [row for row in fit['categories'] if row['id'] in current]
        write_json(path, dict(fit, images=images, annotations=anns, categories=categories))
        selected[tag].update(path=str(path), sha256=file_sha256(path), sources_and_fingerprints=fingerprints)
    return dict(evidence, state='complete', fit_exposed=True, source_and_byte_disjoint=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'inputs', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--inputs-sha256', required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    inputs = checked(args.inputs, args.inputs_sha256)
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'],
         budget['optimizer_updates'], budget['rtx3090_count']) != ('m-owodb', 2, False, 0, 0, 0)
            or inputs['plan_sha256'] != args.plan_sha256 or args.output.exists()):
        raise ValueError('Expected the registered M fit-only calibration preflight')
    result = materialize(plan, inputs, args.output)
    write_json(args.output, dict(**result, formal=False, model_forwards=0, optimizer_updates=0,
                                 plan_sha256=args.plan_sha256, inputs_sha256=args.inputs_sha256))


if __name__ == '__main__':
    main()
