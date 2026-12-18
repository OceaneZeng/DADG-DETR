"""Partition Current Top-50 misses on the M Task 2 prospective control panels."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from tools.owod.diagnostics.prepare_s_task1_diagnostic_rosters import checked
from tools.owod.screening_data import write_json


BUCKETS = ('no_final_geometry', 'geometry_without_rank_one', 'rank_one_missing_from_top50')
SIZES = ('small', 'medium', 'large')
PANELS = ('panel-a', 'panel-b')


def summarize(rows, annotations):
    if rows.keys() != annotations.keys():
        raise ValueError('The archived Current targets differ from the sealed panel annotations')
    groups = {size: Counter() for size in SIZES}
    for key, row in rows.items():
        ann = annotations[key]
        if (str(row['annotation_id']), row['image_id'], row['category']) != (key, ann['image_id'], ann['category_id']):
            raise ValueError(f'Changed Current target identity: {key}')
        if row['typed_top50'] and not row['geometry_retained']:
            raise ValueError(f'Typed match missing geometry: {key}')
        width, height = ann['bbox'][2:]
        area = width * height
        size = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
        if row['typed_top50']:
            bucket = 'typed_top50'
        elif not row['geometry_retained']:
            bucket = BUCKETS[0]
        else:
            bucket = BUCKETS[1] if row['class_rank'] > 1 else BUCKETS[2]
        groups[size][bucket] += 1
    groups['all'] = sum(groups.values(), Counter())
    return {size: dict(ordinary_targets=sum(counts.values()), typed_top50=counts['typed_top50'],
                       misses=sum(counts[b] for b in BUCKETS), buckets={b: counts[b] for b in BUCKETS})
            for size, counts in groups.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = checked(args.plan, args.plan_sha256)
    trained = checked(**plan['training_receipt'])
    scoring = checked(**plan['scoring_plan'])
    result = checked(**plan['comparison'])
    digest = plan['scoring_plan']['sha256']
    if ((plan['protocol'], plan['task'], plan['formal']) != ('m-owodb', 2, False)
            or result['formal'] or result['gate_passed'] or result['optimizer_updates'] != 0
            or result['detector_forwards'] != 768 or trained['plan_sha256'] != digest or result['plan_sha256'] != digest
            or result['training_receipt_sha256'] != plan['training_receipt']['sha256']):
        raise ValueError('Expected the completed fixed M Task 2 prospective scoring control')
    manifest = checked(**scoring['data_manifest'])
    if (manifest['schema_version'], manifest['protocol'], manifest['evaluation']['ap_mode'],
            manifest['evaluation']['iou_threshold']) != (3, 'm-owodb', 'integral', .5):
        raise ValueError('Expected schema-3 author data and VOC integral AP50')
    current = set(manifest['stages'][1]['classes'])
    phases = {phase: {} for phase in ('increment', 'finetune')}
    for panel in PANELS:
        source = scoring['scoring_folds'][panel]
        holdout = checked(source['path'], source['sha256'])
        annotations = {str(row['id']): row for row in holdout['annotations'] if row['category_id'] in current
                       and not any(row.get(flag) for flag in ('difficult', 'iscrowd', 'ignore'))}
        for phase, folds in phases.items():
            entry = result['reports'][phase][panel]
            report = checked(entry['path'], entry['sha256'])
            if (report['detector_checkpoint_sha256'] != trained['endpoints'][phase]['sha256']
                    or report['metrics'] != entry['metrics']):
                raise ValueError(f'Changed phase checkpoint or scoring output: {phase}/{panel}')
            folds[panel] = dict(metrics=entry['metrics'], sizes=summarize(report['current_targets'], annotations))
    increment = [fold['sizes']['all'] for fold in phases['increment'].values()]
    qualifying = [bucket for bucket in BUCKETS if all(row['buckets'][bucket] >= 100
                  and 5 * row['buckets'][bucket] >= 3 * row['misses'] for row in increment)]
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, dict(state='complete', formal=False, plan_sha256=args.plan_sha256,
                                 model_forwards=0, optimizer_updates=0, phases=phases, qualifying=qualifying))


if __name__ == '__main__':
    main()
