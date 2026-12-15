"""Focused regressions for the SD-DETR configuration, model and evaluation."""
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from mmengine.config import Config

from mmdet.datasets.aitod import AITODDataset
from mmdet.evaluation.metrics import AITODMetric
from mmdet.models.losses import WassersteinLoss, wasserstein_loss
from tools.check_aitod import check_split
from tools.smoke_aitod import CONFIG, ROOT, write_fixture


class DataTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'data with spaces'
        write_fixture(self.root)
        env = patch.dict(os.environ, AITOD_DATA_ROOT=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def test_configs_share_one_root_and_matching_labels(self):
        for path in sorted((ROOT / 'configs/SOD').glob('*SD-DETR*.py')):
            with self.subTest(name=path.name):
                cfg = Config.fromfile(str(path))
                version = 'aitodv2' if 'AITODv2' in path.name else 'aitod'
                self.assertFalse(cfg.auto_scale_lr.enable)
                for split in ('train', 'val', 'test'):
                    dataset = cfg[f'{split}_dataloader'].dataset
                    self.assertEqual(Path(dataset.data_root), self.root)
                    name = f'annotations/{version}_{split}.json'
                    self.assertEqual(dataset.ann_file, name)
                    if split != 'train':
                        evaluator = cfg[f'{split}_evaluator']
                        self.assertEqual(Path(evaluator.ann_file),
                                         self.root / name)
                        self.assertEqual(evaluator.proposal_nums[-1], 1500)

    def test_official_archive_names_never_mix_revisions(self):
        folder = self.root / 'annotations'
        for split in ('train', 'val', 'test'):
            dest = f'aitod_{split}_v{1 if split == "test" else 2}.json'
            (folder / f'aitodv2_{split}.json').rename(folder / dest)
        cfg = Config.fromfile(str(CONFIG))
        for split in ('train', 'val'):
            self.assertIn(f'aitod_{split}_v2.json', check_split(cfg, split))
        with self.assertRaises(FileNotFoundError):
            check_split(cfg, 'test')
        v1 = Config.fromfile(str(CONFIG.with_name('AITOD_SD-DETR_NWD_50e.py')))
        self.assertIn('aitod_test_v1.json', check_split(v1, 'test'))

    def test_shared_image_directory_and_decoding(self):
        (self.root / 'train').rename(self.root / 'trainval')
        (self.root / 'val/val.png').rename(self.root / 'trainval/val.png')
        (self.root / 'val').rmdir()
        cfg = Config.fromfile(str(CONFIG))
        for split in ('train', 'val'):
            self.assertIn('trainval', check_split(cfg, split, decode=True))
        self.assertIn('8 boxes', check_split(cfg, 'test', decode=True))

    def test_legacy_evaluator_on_per_class_boxes_and_proposals(self):
        path = self.root / 'annotations/aitodv2_test.json'
        dataset = AITODDataset(
            ann_file=str(path), test_mode=True, pipeline=[],
            data_prefix=dict(img=str(self.root / 'test')))
        boxes = []
        for ann in json.loads(path.read_text())['annotations']:
            x, y, w, h = ann['bbox']
            boxes.append(np.array([[x, y, x + w, y + h, .9]]))
        with contextlib.redirect_stdout(io.StringIO()):
            result = dataset.evaluate([boxes], with_lrp=True)
            self.assertEqual(result['bbox_mAP'], 1.)
            self.assertEqual(result['airplane_oLRP'], 0.)
            result = dataset.evaluate(
                [np.concatenate(boxes)], metric='proposal')
            self.assertEqual(result['AR@1500'], 1.)
            with self.assertRaisesRegex(ValueError, 'per dataset image'):
                dataset.evaluate([])
            with self.assertRaisesRegex(ValueError, 'per class'):
                dataset.evaluate([boxes[:2]])

    def test_invalid_input_fails_before_training(self):
        cfg = Config.fromfile(str(CONFIG))
        path = self.root / 'annotations/aitodv2_train.json'
        raw = path.read_text()
        data = json.loads(raw)
        del data['annotations'][0]['iscrowd']
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'iscrowd'):
            check_split(cfg, 'train')
        data = json.loads(raw)
        data['annotations'][0]['image_id'] = 44
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'unknown image_id'):
            check_split(cfg, 'train')
        data = json.loads(raw)
        data['annotations'][0]['bbox'][2] = 0
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'unusable bbox'):
            check_split(cfg, 'train')
        data = json.loads(raw)
        data['categories'].reverse()
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'categories'):
            check_split(cfg, 'train')
        path.write_text(raw)
        (self.root / 'train/train.png').unlink()
        with self.assertRaisesRegex(ValueError, 'missing image'):
            check_split(cfg, 'train')


class LossTest(unittest.TestCase):

    def test_matches_center_and_size_definition_and_gradients(self):
        pred = torch.tensor([[1., 3., 8., 6.], [2., 2., 4., 5.]],
                            dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[2., 1., 4., 6.], [2., 2., 4., 5.]],
                              dtype=torch.float64)
        center = lambda x: (x[:, :2] + x[:, 2:]) / 2
        radius = lambda x: (x[:, 2:] - x[:, :2]) / 2
        expected = ((center(pred) - center(target)).square() +
                    (radius(pred) - radius(target)).square()).sum(-1) + 1e-7
        values = {
            'w2': expected,
            'sqrt': expected.sqrt(),
            'log': torch.log1p(expected),
            'norm_sqrt': 1 - 1 / (1 + expected.sqrt()),
            'exp': 1 - torch.exp(-expected.sqrt() / 12.8)
        }
        for mode, reference in values.items():
            actual = wasserstein_loss(
                pred, target, reduction='none', mode=mode)
            torch.testing.assert_close(actual, reference)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaisesRegex(ValueError, 'mode'):
            wasserstein_loss(pred, target, mode='invalid')
        with self.assertRaisesRegex(ValueError, 'constant'):
            wasserstein_loss(pred, target, constant=0)

    def test_half_precision_large_offsets_and_zero_weights(self):
        pred = torch.zeros((3, 4), dtype=torch.float16, requires_grad=True)
        target = torch.full_like(pred, 799)
        values = WassersteinLoss(mode='w2', reduction='none')(pred, target)
        self.assertTrue(torch.isfinite(values).all())
        for weight in [torch.zeros(3), torch.zeros(3, 4)]:
            zero = WassersteinLoss(reduction='none')(pred, target, weight)
            torch.testing.assert_close(zero, torch.zeros(3))
        zero.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        empty = pred[:0]
        self.assertEqual(WassersteinLoss()(empty, empty).item(), 0)
        self.assertEqual(WassersteinLoss(reduction='none')(empty, empty).shape,
                         (0, ))


class MetricTest(unittest.TestCase):

    def evaluate(self, empty=False, **kwargs):
        boxes = torch.tensor([[4., 4., 10., 10.]])
        prediction = dict(
            bboxes=boxes, scores=torch.tensor([0.99]), labels=torch.tensor([0]))
        if empty:
            prediction = {k: v[:0] for k, v in prediction.items()}
        sample = dict(
            pred_instances=prediction, img_id=1, ori_shape=(32, 32),
            instances=[dict(bbox=boxes[0].tolist(), bbox_label=0)])
        metric = AITODMetric(**kwargs)
        metric.dataset_meta = dict(classes=('synthetic', ))
        metric.process({}, [sample])
        with contextlib.redirect_stdout(io.StringIO()):
            return metric.evaluate(size=1)

    def test_perfect_box_and_single_threshold_classwise(self):
        result = self.evaluate(classwise=True, iou_thrs=[0.5])
        self.assertEqual(result['coco/bbox_mAP'], 1.)
        self.assertEqual(result['coco/bbox_mAP_vt'], 1.)
        self.assertEqual(result['coco/synthetic_precision'], 1.)

    def test_proposal_keys_follow_limits_and_size_ranges(self):
        for cap in (1000, 1500):
            result = self.evaluate(
                metric='proposal', proposal_nums=(100, 300, cap))
            self.assertEqual(result[f'coco/AR@{cap}'], 1.)
            self.assertEqual(result[f'coco/AR_vt@{cap}'], 1.)
            self.assertIn(f'coco/AR_m@{cap}', result)
            self.assertNotIn(f'coco/AR_l@{cap}', result)

    def test_explicit_export_matches_memory_path(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / 'predictions'
            exported = self.evaluate(outfile_prefix=str(prefix))
            self.assertEqual(exported, self.evaluate())
            self.assertEqual(json.loads(prefix.with_suffix(
                '.bbox.json').read_text())[0]['bbox'], [4., 4., 6., 6.])
            formatted = self.evaluate(
                format_only=True, outfile_prefix=str(prefix))
            self.assertEqual(formatted, {})

    def test_invalid_options_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'proposal limits'):
            self.evaluate(proposal_nums=(100, 100, 1500))
        with self.assertRaisesRegex(ValueError, 'thresholds'):
            self.evaluate(iou_thrs=[0.75, 0.5])
        with self.assertRaisesRegex(ValueError, 'outfile_prefix'):
            self.evaluate(outfile_prefix='')
        self.assertEqual(self.evaluate(metric_items='mAP'),
                         {'coco/bbox_mAP': 1.})

    def test_no_detections_is_zero_not_a_missing_result(self):
        result = self.evaluate(empty=True)
        self.assertTrue(math.isfinite(result['coco/bbox_mAP']))
        self.assertEqual(result['coco/bbox_mAP'], 0.)


if __name__ == '__main__':
    unittest.main()
