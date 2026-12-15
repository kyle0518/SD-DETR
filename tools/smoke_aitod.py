"""Run one CPU training step, validation, checkpoint reload and AI-TOD test."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from mmengine.config import Config

from mmdet.datasets.aitod import AITODDataset

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/SOD/AITODv2_SD-DETR_2stages_NWD_60e.py'


def write_fixture(root):
    """Generate three distinct synthetic images, never user data."""
    (root / 'annotations').mkdir(parents=True)
    classes = AITODDataset.METAINFO['classes']
    categories = [dict(id=i, name=name) for i, name in enumerate(classes, 1)]
    for split_id, split in enumerate(('train', 'val', 'test'), 1):
        (root / split).mkdir()
        pixels = np.zeros((96, 96, 3), dtype=np.uint8)
        boxes = []
        for i, category in enumerate(categories):
            x, y = 3 + i % 4 * 22 + split_id, 8 + i // 4 * 35
            side = 5 + i
            pixels[y:y + side, x:x + side] = (180, 90 + i * 10, 70 * split_id)
            boxes.append(dict(
                id=i + 1, image_id=split_id, category_id=category['id'],
                bbox=[x, y, side, side], area=side**2, iscrowd=0))
        filename = split + '.png'
        if not cv2.imwrite(str(root / split / filename), pixels):
            raise OSError(f'could not write {filename}')
        image = dict(id=split_id, file_name=filename, width=96, height=96)
        labels = dict(images=[image], categories=categories, annotations=boxes)
        path = root / 'annotations' / f'aitodv2_{split}.json'
        path.write_text(json.dumps(labels), encoding='utf-8')


def smoke(work):
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f'--work-dir must be empty: {work}')
    root = work / 'fixture'
    write_fixture(root)
    os.environ['AITOD_DATA_ROOT'] = str(root)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    cfg = Config.fromfile(str(CONFIG))
    # Keep the actual backbone, encoder, decoder and NWD loss. Smaller spatial
    # dimensions and fewer proposals keep this functional check practical.
    cfg.model.backbone.init_cfg = None
    cfg.model.num_queries = 20
    cfg.model.test_cfg.max_per_img = 20
    cfg.train_cfg.update(max_epochs=1, val_interval=1)
    cfg.param_scheduler = []
    cfg.randomness = dict(seed=42)
    cfg.log_level = 'WARNING'
    cfg.default_hooks.logger.interval = 1
    cfg.default_hooks.checkpoint.update(
        interval=1, save_optimizer=False, save_param_scheduler=False)
    for split in ('train', 'val', 'test'):
        loader = cfg[f'{split}_dataloader']
        loader.update(batch_size=1, num_workers=0, persistent_workers=False)
        for transform in loader.dataset.pipeline:
            if transform.type == 'Resize':
                transform.scale = (96, 96)
    cfg.test_evaluator.outfile_prefix = str(work / 'predictions')
    config_path = work / 'smoke.py'
    cfg.dump(str(config_path))

    def run(tool, *args):
        print(f'Running {tool}', flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / 'tools' / tool), str(config_path),
             *map(str, args)], check=True)

    run('check_aitod.py', '--decode', '--splits', 'train', 'val', 'test')
    run('train.py', '--work-dir', work / 'train')
    checkpoint = work / 'train/epoch_1.pth'
    scalars, = (work / 'train').glob('*/vis_data/scalars.json')
    rows = [json.loads(line) for line in scalars.read_text().splitlines()]
    if not any(
            row.get('iter') == 1 and math.isfinite(row['loss'])
            and math.isfinite(row['grad_norm']) for row in rows):
        raise RuntimeError('missing or nonfinite training step')
    if not any(0 <= row.get('coco/bbox_mAP', -1) <= 1 for row in rows):
        raise RuntimeError('missing or invalid validation result')
    run('test.py', checkpoint, '--work-dir', work / 'test')
    test_log, = (work / 'test').glob('*/*.json')
    if not 0 <= json.loads(test_log.read_text())['coco/bbox_mAP'] <= 1:
        raise RuntimeError('invalid test result')
    results = json.loads((work / 'predictions.bbox.json').read_text())
    if (len(results) != 20 or not all(
            row['image_id'] == 3 and 1 <= row['category_id'] <= 8
            and len(row['bbox']) == 4 and 0 <= row['score'] <= 1
            and all(math.isfinite(v) for v in row['bbox'])
            for row in results)):
        raise RuntimeError('unexpected synthetic prediction records')
    # Public AI-TOD-v2 releases may not contain test annotations. Ensure
    # --split val really switches both the images and the ground truth.
    labels = root / 'annotations/aitodv2_test.json'
    hidden = labels.with_suffix('.hidden')
    labels.rename(hidden)
    try:
        run('test.py', checkpoint, '--split', 'val', '--work-dir',
            work / 'validation', '--cfg-options',
            f'test_evaluator.outfile_prefix={work / "val-predictions"}')
    finally:
        hidden.rename(labels)
    val = json.loads((work / 'val-predictions.bbox.json').read_text())
    if len(val) != 20 or not all(row['image_id'] == 2 for row in val):
        raise RuntimeError('wrong image set for --split val')
    print('PASS: one training step, validation, checkpoint reload, '
          '20 finite test predictions. Synthetic data only; not a score.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--work-dir', type=Path,
        help='retain fixture, config, logs, checkpoint and predictions '
        'in a new or empty directory (temporary by default)')
    args = parser.parse_args()
    if args.work_dir:
        try:
            smoke(args.work_dir.resolve())
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        with tempfile.TemporaryDirectory() as path:
            smoke(Path(path))


if __name__ == '__main__':
    main()
