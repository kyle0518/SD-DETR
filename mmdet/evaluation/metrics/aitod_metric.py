import os.path as osp
import tempfile
from collections import OrderedDict
from contextlib import nullcontext
from typing import Dict

import numpy as np
from aitodpycocotools.cocoeval import COCOeval
from mmengine.fileio import load
from mmengine.logging import MMLogger
from terminaltables import AsciiTable

from mmdet.datasets.api_wrappers import COCO
from mmdet.registry import METRICS
from .coco_metric import CocoMetric


@METRICS.register_module()
class AITODMetric(CocoMetric):
    """AI-TOD's four size ranges and oLRP with MMDetection's COCO interface."""

    def __init__(self, *args, with_lrp=True, classwise_lrp=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.with_lrp = with_lrp
        self.classwise_lrp = classwise_lrp and with_lrp
        if isinstance(self.metric_items, str):
            self.metric_items = [self.metric_items]
        if self.outfile_prefix == '':
            raise ValueError('outfile_prefix cannot be empty')

    def compute_metrics(self, results: list) -> Dict[str, float]:
        if not results:
            raise ValueError('AI-TOD evaluation needs at least one image')
        # Keep exported JSON when the caller requested an output prefix.
        directory = (tempfile.TemporaryDirectory() if self.outfile_prefix is None
                     else nullcontext())
        with directory as tmp:
            prefix = self.outfile_prefix or osp.join(tmp, 'results')
            return self._evaluate(results, prefix)

    def _evaluate(self, results, prefix):
        logger = MMLogger.get_current_instance()
        gts, preds = zip(*results)
        if self._coco_api is None:
            path = self.gt_to_coco_json(gt_dicts=gts, outfile_prefix=prefix)
            self._coco_api = COCO(path)
        if self.cat_ids is None:
            self.cat_ids = self._coco_api.get_cat_ids(
                cat_names=self.dataset_meta['classes'])
        if self.img_ids is None:
            self.img_ids = self._coco_api.get_img_ids()

        # At 1,500 queries per image a full evaluation can write millions of
        # detections. Skip the dump/load cycle unless an export or masks need it.
        export = self.outfile_prefix is not None or 'segm' in self.metrics
        result_files = self.results2json(preds, prefix) if export else None
        output = OrderedDict()
        if self.format_only:
            logger.info(f'Results saved to {prefix}.*.json')
            return output

        thresholds = np.atleast_1d(np.asarray(self.iou_thrs, dtype=float))
        if (thresholds.ndim != 1 or not thresholds.size
                or not np.all((thresholds > 0) & (thresholds <= 1))
                or np.any(np.diff(thresholds) <= 0)):
            raise ValueError('use increasing IoU thresholds in (0, 1]')
        if self.with_lrp and thresholds[0] == 1:
            raise ValueError('oLRP needs a first IoU threshold below 1')

        for metric in self.metrics:
            if metric == 'proposal_fast':
                ar = self.fast_eval_recall(
                    preds, self.proposal_nums, thresholds, logger=logger)
                for limit, recall in zip(self.proposal_nums, ar):
                    output[f'AR@{limit}'] = float(recall)
                continue

            if result_files is not None and metric not in result_files:
                raise KeyError(f'{metric} is not in results')
            if (len(self.proposal_nums) != 3
                    or sorted(set(self.proposal_nums)) != self.proposal_nums
                    or self.proposal_nums[0] <= 0):
                raise ValueError(
                    'AI-TOD requires three increasing positive proposal limits')
            if result_files is None:
                predictions = [
                    dict(image_id=p['img_id'], bbox=self.xyxy2xywh(box),
                         score=float(score), category_id=self.cat_ids[label])
                    for p in preds
                    for box, score, label in zip(p['bboxes'], p['scores'],
                                                 p['labels'])
                ]
            else:
                predictions = load(result_files[metric])
            if metric == 'segm':
                for prediction in predictions:
                    # Mask evaluation must use mask area, not bounding box area.
                    prediction.pop('bbox', None)
            if predictions:
                detections = self._coco_api.loadRes(predictions)
            else:
                # pycocotools.loadRes reads predictions[0]. An empty set of
                # predictions still has well-defined recall on annotated data.
                detections = COCO()
                detections.dataset = dict(
                    images=self._coco_api.dataset['images'],
                    categories=self._coco_api.dataset['categories'],
                    annotations=[])
                detections.createIndex()

            proposal = metric == 'proposal'
            evaluator = COCOeval(self._coco_api, detections,
                                 'bbox' if proposal else metric)
            evaluator.params.catIds = self.cat_ids
            evaluator.params.imgIds = self.img_ids
            evaluator.params.maxDets = list(self.proposal_nums)
            evaluator.params.iouThrs = thresholds
            evaluator.params.useCats = int(not proposal)
            evaluator.evaluate()
            evaluator.accumulate(with_lrp=self.with_lrp)
            evaluator.summarize()

            # The AI-TOD evaluator returns 19 statistics. Recall labels must
            # reflect the *configured* limits, not COCO's default 1,000.
            cap = self.proposal_nums[-1]
            ap = ['mAP', 'mAP_25', 'mAP_50', 'mAP_75', 'mAP_vt', 'mAP_t',
                  'mAP_s', 'mAP_m']
            ar = [f'AR@{n}' for n in self.proposal_nums]
            ar += [f'AR_{size}@{cap}' for size in ('vt', 't', 's', 'm')]
            lrp = ['oLRP', 'oLRP_Localisation', 'oLRP_false_positive',
                   'oLRP_false_negative']
            names = ap + ar + lrp
            if self.metric_items is not None:
                items = self.metric_items
            elif proposal:
                items = ar
            else:
                # Default thresholds start at 0.50; do not report AP@0.25.
                items = [ap[0], *ap[2:], *lrp]

            for item in items:
                if item not in names:
                    raise KeyError(f'Unknown AI-TOD metric: {item}')
                key = item if proposal else f'{metric}_{item}'
                output[key] = float(f'{evaluator.stats[names.index(item)]:.3f}')

            if self.classwise_lrp and not proposal:
                for category, values in zip(evaluator.params.catIds,
                                            evaluator.eval['olrp']):
                    name = self._coco_api.loadCats([category])[0]['name']
                    output[f'{name}_oLRP'] = round(float(values[0, -1]), 3)
            if self.classwise and not proposal:
                self._classwise(evaluator, output, logger)
        return output

    def _classwise(self, evaluator, output, logger):
        # precision shape: IoU, recall, category, area range, detection limit.
        precisions = evaluator.eval['precision']
        rows = [['category', 'mAP', 'mAP_50', 'mAP_75', 'mAP_vt', 'mAP_t',
                 'mAP_s', 'mAP_m']]

        def average(values):
            valid = values[values > -1]
            return round(float(valid.mean()), 3) if valid.size else float('nan')

        for i, cat_id in enumerate(evaluator.params.catIds):
            name = self._coco_api.loadCats([cat_id])[0]['name']
            scores = precisions[:, :, i, :, -1]
            overall = average(scores[:, :, 0])
            output[f'{name}_precision'] = overall
            iou_results = [
                average(scores[np.isclose(evaluator.params.iouThrs, t), :, 0])
                for t in (0.5, 0.75)
            ]
            sizes = [average(scores[:, :, a]) for a in range(1, 5)]
            rows.append([name, overall, *iou_results, *sizes])
        logger.info('\n' + AsciiTable(rows).table)
