"""Check the local image and annotation paths resolved by an SD-DETR config."""
import argparse
import json
import math
from pathlib import Path

from mmengine.config import Config

from mmdet.datasets.aitod import AITODDataset


def records(data, key):
    rows = data.get(key)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'expected a non-empty {key} list')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or type(row.get('id')) is not int:
            raise ValueError(f'{key} require integer IDs')
        if row['id'] in seen:
            raise ValueError(f'duplicate {key} ID {row["id"]}')
        seen.add(row['id'])
        yield row


def check_split(cfg, split, decode=False):
    """Validate an annotated split without loading a model or a checkpoint."""
    dataset = cfg[f'{split}_dataloader'].dataset
    root = Path(dataset.data_root)
    annotation_file = root / dataset.ann_file
    image_dir = root / dataset.data_prefix.img
    if split != 'train':
        evaluator_file = Path(cfg[f'{split}_evaluator'].ann_file)
        if evaluator_file.resolve() != annotation_file.resolve():
            raise ValueError('loader and evaluator point to different labels')

    with annotation_file.open(encoding='utf-8') as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError('expected a COCO JSON object')
    categories = {row['id']: row.get('name')
                  for row in records(data, 'categories')}
    # CocoDataset assigns labels in JSON category order, not numeric ID order.
    expected = AITODDataset.METAINFO['classes']
    if tuple(categories.values()) != tuple(expected):
        raise ValueError(f'expected AI-TOD categories in this order: {expected}')

    images = {}
    for row in records(data, 'images'):
        name = row.get('file_name')
        if (not isinstance(name, str) or not name or Path(name).is_absolute()
                or '..' in Path(name).parts):
            raise ValueError(f'invalid relative image path: {name}')
        image = image_dir / name
        if not image.is_file():
            raise ValueError(f'missing image: {image}')
        size = (row.get('width'), row.get('height'))
        if not all(type(n) is int and n > 0 for n in size):
            raise ValueError(f'invalid image dimensions: {name}')
        if decode:
            import cv2
            pixels = cv2.imread(str(image))
            if pixels is None or pixels.shape[1::-1] != size:
                raise ValueError(f'cannot decode or wrong dimensions: {name}')
        images[row['id']] = size

    count = 0
    for ann in records(data, 'annotations'):
        for field, table in (('image_id', images), ('category_id', categories)):
            if type(ann.get(field)) is not int or ann[field] not in table:
                raise ValueError(f'annotation {ann["id"]}: unknown {field}')
        if ann.get('iscrowd') not in (0, 1):
            raise ValueError(f'annotation {ann["id"]}: expected iscrowd 0 or 1')
        box = ann.get('bbox')
        if (not isinstance(box, list) or len(box) != 4 or not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in [*box, ann.get('area')])):
            raise ValueError(f'annotation {ann["id"]}: invalid bbox or area')
        x, y, width, height = box
        image_w, image_h = images[ann['image_id']]
        if (min(width, height) < 1 or ann['area'] <= 0 or x >= image_w
                or y >= image_h or x + width <= 0 or y + height <= 0):
            raise ValueError(f'annotation {ann["id"]}: unusable bbox or area')
        count += 1

    return (f'{split}: {len(images)} images, {count} boxes, '
            f'{len(categories)} classes | {annotation_file} | {image_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='local SD-DETR Python config')
    parser.add_argument(
        '--splits', nargs='+', choices=('train', 'val', 'test'),
        default=('train', 'val'),
        help='annotated splits to check (default: train val)')
    parser.add_argument(
        '--decode', action='store_true',
        help='also open every image and compare its shape to the JSON')
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    for split in args.splits:
        try:
            print(check_split(cfg, split, args.decode))
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            parser.error(f'{split}: {exc}')


if __name__ == '__main__':
    main()
