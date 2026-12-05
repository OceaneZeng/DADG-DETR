"""Seal the G0-2 fit and validation split using only M Task 1 training sources."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from filelock import FileLock

from tools.owod.prepare_benchmarks import read_voc, subset as serialize_voc
from tools.owod.protocol import file_sha256, read_json, resolve_image_root, resolve_manifest_path
from tools.owod.screening_data import select_images, subset


MANIFEST = Path('data/owod/m-owodb/split_manifest.json')
MANIFEST_SHA256 = 'a5bd4b44dbded3f7f5e62bc3e95e2f69ac9f3eedcead3b3daeb64c32a59daa94'
FIT_IMAGES, VALIDATION_IMAGES = 14896, 1655
SEED = 42


def write_sealed(path, data):
    payload = (json.dumps(data, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f'Sealed input changed: {path}')
    else:
        temp = path.with_suffix('.json.tmp')
        temp.write_bytes(payload)
        temp.replace(path)
    return sha256(payload).hexdigest()


def seal(output):
    if file_sha256(MANIFEST) != MANIFEST_SHA256:
        raise ValueError('Expected the registered M-OWODB manifest')
    manifest = read_json(MANIFEST)
    stage = manifest['stages'][0]
    official = manifest['splits']['t1_train']
    author_test = set(manifest['evaluation']['image_source_ids'])
    if len(official) != FIT_IMAGES + VALIDATION_IMAGES or len(set(official)) != len(official):
        raise ValueError('M Task 1 training-source budget or identities changed')
    if author_test.intersection(official):
        raise ValueError('The official training-source roster intersects author test identities')

    annotation = resolve_manifest_path(MANIFEST.resolve(), stage['files']['increment_train'])
    annotation_hash = stage['sha256']['increment_train']
    if file_sha256(annotation) != annotation_hash:
        raise ValueError('The official Task 1 training annotations changed')
    release = read_json(annotation)
    image_by_source = {row['owod_source_id']: row for row in release['images']}
    known = set(stage['classes'])
    proxy = set(stage['unknown_classes'])
    if len(release['images']) != len(official) or set(image_by_source) != set(official):
        raise ValueError('The annotation and author training images disagree')
    if {row['category_id'] for row in release['annotations']} != known:
        raise ValueError('The fit annotations must contain only Task 1 released categories')

    image_root = resolve_image_root(MANIFEST.resolve(), manifest)
    print(f'Hashing {len(official)} official Task 1 training images', flush=True)
    image_hashes = {source: file_sha256(image_root / image_by_source[source]['file_name']) for source in official}
    counts = Counter(image_hashes.values())
    aliases = {source for source, digest in image_hashes.items() if counts[digest] > 1}
    heldout = select_images(release, VALIDATION_IMAGES, stage['classes'], SEED, excluded=aliases)
    fit = set(official) - heldout
    fit_data = subset(release, fit, known)
    heldout_order = [source for source in official if source in heldout]

    print(f'Reading source annotations for {len(heldout)} held-out training images', flush=True)
    voc_root = image_root.parent
    xml_hashes = {source: file_sha256(voc_root / 'Annotations' / f'{source}.xml') for source in heldout_order}
    raw = {source: read_voc(voc_root, source) for source in heldout_order}
    if any(raw[source][0] != image_by_source[source] for source in heldout_order):
        raise ValueError('Validation metadata differs between signed training annotations and source XML')
    validation_data = serialize_voc(heldout_order, known | proxy, raw)
    released_validation = subset(release, heldout, known)
    xml_released = [row for row in validation_data['annotations'] if row['category_id'] in known]
    annotation_id = 'owod_source_annotation_id'
    original_rows = {row[annotation_id]: {k: v for k, v in row.items() if k != 'id'}
                     for row in released_validation['annotations']}
    source_rows = {row[annotation_id]: {k: v for k, v in row.items() if k != 'id'} for row in xml_released}
    if original_rows != source_rows or len(source_rows) != len(xml_released):
        raise ValueError('The XML changed released-class boxes in the held-out data')
    ordinary = Counter(row['category_id'] for row in validation_data['annotations']
                       if not row.get('difficult') and min(row['bbox'][2:]) > 0)
    proxy_boxes = sum(ordinary[category] for category in proxy)
    if not known <= ordinary.keys():
        raise ValueError('Validation must cover all released classes')

    validation_name = 'validation.json' if proxy_boxes else 'validation-released-only.json'
    files = {'fit': ('fit.json', fit_data), 'validation': (validation_name, validation_data)}
    pinned = {role: {'file': path, 'sha256': write_sealed(output / path, data), 'images': len(data['images'])}
              for role, (path, data) in files.items()}
    state = 'ready' if proxy_boxes else 'blocked_missing_proxy_unknown_annotations'
    seal = dict(protocol='m-owodb', task=1, formal=False, seed=SEED, state=state, files=pinned,
                manifest_sha256=MANIFEST_SHA256, official_increment_annotation_sha256=annotation_hash,
                official_training_images=len(official), duplicate_training_byte_identities=len(aliases),
                fit_validation_source_overlap=0, fit_validation_byte_overlap=0, author_test_source_overlap=0,
                known_category_ids=stage['classes'], proxy_unknown_category_ids=stage['unknown_classes'],
                validation_ordinary_box_counts=dict(ordinary), validation_proxy_unknown_boxes=proxy_boxes,
                image_sha256_by_source=image_hashes, validation_xml_sha256_by_source=xml_hashes)
    digest = write_sealed(output / 'seal.json', seal)
    print(f'Sealed {len(fit)} fit and {len(heldout)} validation images with {proxy_boxes} proxy unknown boxes')
    print(f'SHA256 {digest} {output / "seal.json"}')
    if not proxy_boxes:
        print('Training admission is blocked until the validation set has evaluable proxy unknown annotations.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'seal.lock'), timeout=0):
        seal(args.output)


if __name__ == '__main__':
    main()
