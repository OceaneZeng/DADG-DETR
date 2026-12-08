"""Seal an S Task 2 training mask and an independent training-source holdout."""

from argparse import ArgumentParser
from pathlib import Path

from tools.owod.protocol import file_sha256, read_json, resolve_image_root, stage_files
from tools.owod.screening_data import merge_training, screening_files, select_images, source_ids, subset, write_json


def seal_data(manifest_path, screen, screen_sha256, output):
    if file_sha256(screen) != screen_sha256:
        raise ValueError('The registered S Task 1 screening plan has changed')
    manifest, parent_files = screening_files(manifest_path, screen, 0)
    _, screen_files = screening_files(manifest_path, screen, 1)
    if manifest['protocol'] != 's-owodb':
        raise ValueError('Expected the S-OWODB author manifest')

    previous, current = (stage['classes'] for stage in manifest['stages'][:2])
    visible, hidden = current[::2], current[1::2]
    increment = read_json(screen_files['increment_train'])
    memory = read_json(screen_files['train'])
    _, first = stage_files(manifest_path, 0)
    _, second = stage_files(manifest_path, 1)
    pool = merge_training([read_json(first['increment_train']), read_json(second['increment_train'])])
    roles = {
        'parent_training': read_json(parent_files['increment_train'])['images'],
        'parent_validation': read_json(parent_files['full_val'])['images'],
        'increment': increment['images'],
        'memory': memory['images'],
        'author_test': read_json(second['full_val'])['images'],
    }
    excluded = {image['owod_source_id'] for images in roles.values() for image in images}
    heldout_ids = select_images(pool, 1024, previous + current, seed=42, excluded=excluded)
    holdout = subset(pool, heldout_ids, previous + current)
    if len(holdout['images']) != len(heldout_ids) or source_ids(holdout) != heldout_ids:
        raise ValueError('The sealed holdout has duplicate or inconsistent source IDs')

    root = resolve_image_root(manifest_path, manifest)
    holdout_files = {root / image['file_name'] for image in holdout['images']}
    holdout_hashes = {file_sha256(path) for path in holdout_files}
    holdout_sizes = {path.stat().st_size for path in holdout_files}
    if len(holdout_hashes) != len(heldout_ids):
        raise ValueError('The sealed holdout contains byte-identical images')
    checked_files = set()
    overlaps = {}
    for role, images in roles.items():
        files = {root / image['file_name'] for image in images}
        candidates = files - checked_files
        if any(path.stat().st_size in holdout_sizes and file_sha256(path) in holdout_hashes for path in candidates):
            raise ValueError(f'Byte-identical holdout and {role} image')
        checked_files.update(files)
        overlaps[role] = {'source_ids': 0, 'byte_identical': 0, 'images_checked': len(files)}

    files = {}
    for role, data, classes in (('increment', increment, visible), ('balanced_finetune', memory, previous + visible),
                                ('holdout', holdout, previous + current)):
        masked = subset(data, source_ids(data), classes)
        masked['categories'] = [entry for entry in masked['categories'] if entry['id'] in classes]
        if {ann['category_id'] for ann in masked['annotations'] if not ann.get('difficult', 0)} != set(classes):
            raise ValueError(f'Missing positive class coverage in {role}')
        path = output / f'{role}.json'
        write_json(path, masked)
        files[role] = {'path': str(path), 'sha256': file_sha256(path), 'images': len(masked['images'])}
    report = {
        'protocol': 's-owodb', 'task': 2, 'formal': False, 'author_test_evaluations': 0,
        'data_manifest': {'path': str(manifest_path), 'sha256': file_sha256(manifest_path)},
        'parent_screen': {'path': str(screen), 'sha256': screen_sha256},
        'training_class_mask': {'visible_current': visible, 'hidden_current': hidden},
        'holdout_selection': {'seed': 42, 'source': 'released Task 1 and Task 2 training annotations'},
        'files': files, 'holdout_overlaps': overlaps,
    }
    write_json(output / 'seal.json', report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--parent-screen', type=Path, required=True)
    parser.add_argument('--parent-screen-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seal_data(args.manifest.resolve(), args.parent_screen.resolve(), args.parent_screen_sha256, args.output.resolve())


if __name__ == '__main__':
    main()
