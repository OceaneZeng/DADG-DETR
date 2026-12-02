"""Check supervision and new source capacity for the M Task 2 positive rank loss."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from tools.analysis.m_task2_size_capacity import box_size, role_inputs
from tools.owod.manage_data import required_stems
from tools.owod.prepare_m_task2_score_holdout import alias, candidate_annotations, ordinary, protected_files
from tools.owod.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.protocol import file_sha256
from tools.owod.screening_data import write_json


def fit_support(calibration, checkpoint):
    if (calibration['state'] != 'complete' or calibration['formal'] or not calibration['fit_exposed']
            or calibration['optimizer_updates'] or calibration['detector_checkpoint_sha256'] != checkpoint['sha256']):
        raise ValueError('Changed fit-only calibration evidence or round-6 source')
    summary = {}
    for panel, reference in calibration['panels'].items():
        report = checked(reference['path'], reference['sha256'])
        if report['calibration'] != reference['calibration']:
            raise ValueError(f'Changed archived fit quality context: {panel}')
        eligible = [row['calibration'] for row in report['quality_support'].values() if 'calibration' in row]
        if len(eligible) != report['calibration']['primary_targets']:
            raise ValueError(f'Changed archived fit targets: {panel}')
        eligible_count = sum(any(cell['continuous_iou'] > .50 for cell in row['cells']) for row in eligible)
        summary[panel] = dict(voc_supported_targets=len(eligible), native_box_iou_supported_targets=eligible_count)
    return summary


def find_panels(records, labels, current, previous, admission, capacity, seed):
    support = {source: sum(ordinary(ann) and ann['category_id'] in current and box_size(ann) != 'small'
                           for ann in rows) for source, (_, rows) in records.items()}
    panels = {}
    for index in range(2):
        panel = f'panel-{chr(ord("a") + index)}'
        order = sorted(records, key=lambda source: sha256(f'{seed}/{panel}/{source}'.encode()).digest())
        selected, counts = {}, Counter()
        medium_large = 0
        for category in sorted(previous, key=lambda cat: (sum(cat in items for items in labels.values()), cat)):
            for source in order:
                if counts[category] >= capacity['previous_ordinary_images_per_class'] or len(selected) >= capacity['max_images']:
                    break
                if source in selected or category not in labels[source]:
                    continue
                if fingerprint := admission(source):
                    selected[source] = fingerprint
                    counts.update(labels[source])
                    medium_large += support[source]
        for source in order:
            if medium_large >= capacity['current_medium_large'] or len(selected) >= capacity['max_images']:
                break
            if source not in selected and support[source] and (fingerprint := admission(source)):
                selected[source] = fingerprint
                counts.update(labels[source])
                medium_large += support[source]
        panels[panel] = dict(images=len(selected), ordinary_medium_large_current=medium_large,
                             ordinary_previous_images={cat: counts[cat] for cat in sorted(previous)},
                             source_and_sha256=selected,
                             passed=medium_large >= capacity['current_medium_large'] and all(
                                 counts[cat] >= capacity['previous_ordinary_images_per_class'] for cat in previous))
    return panels


def preflight(plan, inputs, output, digest):
    cutoff = checked(inputs['cutoff_archive']['path'], plan['cutoff_archive']['sha256'])
    calibration = checked(**inputs['calibration'])
    if (cutoff['state'] != 'complete' or not cutoff['archived_ranks_reproduced'] or cutoff['formal']
            or cutoff['detector_checkpoint_sha256'] != plan['checkpoint']['sha256']
            or cutoff['calibration_plan_sha256'] != calibration['plan_sha256']):
        raise ValueError('Changed archived cutoff competition evidence')
    fit = fit_support(calibration, plan['checkpoint'])
    old_inputs = checked(**inputs['original_capacity_input_map'])
    capacity_plan = checked(**old_inputs['plan'])
    release, official, root, current, protected, historical, scored, excluded = role_inputs(capacity_plan, old_inputs)
    prior = checked(**inputs['used_size_panels'])
    if (not prior['final_seal'] or not prior['content_disjoint'] or set(prior['current_class_ids']) != current
            or sum(row['images'] for row in prior['folds'].values()) != 167):
        raise ValueError('Changed prior M Task 2 size-specific panel seal')
    for name, ref in prior['folds'].items():
        panel = checked(ref['path'], ref['sha256'])
        sources = {item['owod_source_id'] for item in panel['images']}
        if sources != ref['sources_and_fingerprints'].keys():
            raise ValueError(f'Changed prior scored source binding: {name}')
        protected[f'size-specific/{name}'] = [(row['owod_source_id'], root / row['file_name']) for row in panel['images']]
        scored.update(ref['sources_and_fingerprints'])
        excluded.update(map(alias, sources))
    manifest = checked(**inputs['manifest'])
    previous = set(manifest['stages'][0]['classes'])
    if current != set(manifest['stages'][1]['classes']) or previous & current:
        raise ValueError('Changed Previous and Current roles')
    xml_hash = sha256()
    for source in required_stems('m-owodb'):
        xml_hash.update(source.encode())
        xml_hash.update((root.parent / 'Annotations' / f'{source}.xml').read_bytes())
    if xml_hash.hexdigest() != manifest['source_hashes']['author_xml_collection_sha256']:
        raise ValueError('Changed the author annotation collection used to read Previous labels')
    candidates = {source: image for source, image in official.items() if alias(source) not in excluded}
    records, labels = candidate_annotations(root.parent, candidates, release, previous | current, current)
    by_size, missing = protected_files(root, Path(old_inputs['coco_root']), protected, historical)
    if missing:
        raise ValueError(f'Unresolved protected input bytes: {len(missing)} sources')
    used_hashes = {digest for values in historical.values() for digest in values} | set(scored.values())
    used_sources, fingerprints = set(excluded), {}

    def admission(source):
        normalized = alias(source)
        if normalized in used_sources:
            return None
        if source not in fingerprints:
            image = root / official[source]['file_name']
            used_hashes.update(file_sha256(path) for path in by_size.pop(image.stat().st_size, []))
            fingerprints[source] = file_sha256(image)
        fingerprint = fingerprints[source]
        if fingerprint in used_hashes:
            return None
        used_sources.add(normalized)
        used_hashes.add(fingerprint)
        return fingerprint

    panels = find_panels(records, labels, current, previous, admission, inputs['capacity'], digest)
    scope_passed = all(row['native_box_iou_supported_targets'] >= inputs['capacity']['minimum_fit_support']
                       for row in fit.values())
    write_json(output, dict(state='complete', formal=False, model_forwards=0, optimizer_updates=0, plan_sha256=digest,
                            preflight_only=True, materialized=False, fit=fit, candidate_images=len(candidates), panels=panels,
                            passed=scope_passed and all(row['passed'] for row in panels.values())))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('plan', 'inputs', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--inputs-sha256', required=True)
    args = parser.parse_args()
    plan, inputs = checked(args.plan, args.plan_sha256), checked(args.inputs, args.inputs_sha256)
    budget = plan['budget']
    if ((plan['protocol'], plan['task'], plan['formal'], budget['model_forwards'],
         budget['optimizer_updates'], budget['rtx3090_count']) != ('m-owodb', 2, False, 0, 0, 0)
            or inputs['plan_sha256'] != args.plan_sha256):
        raise ValueError('Expected the registered M Task 2 opt-in fit and source preflight')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.parent / 'run.lock'), timeout=0):
        if args.output.exists():
            raise FileExistsError(args.output)
        preflight(plan, inputs, args.output, args.plan_sha256)


if __name__ == '__main__':
    main()
