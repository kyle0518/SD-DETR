"""AI-TOD dataset and compatibility for the pre-MMEngine evaluation API."""
import numpy as np

from mmdet.registry import DATASETS
from .coco import CocoDataset


@DATASETS.register_module()
class AITODDataset(CocoDataset):
    """Eight-category tiny object dataset with COCO-style annotations."""

    METAINFO = {
        'classes':
        ('airplane', 'bridge', 'storage-tank', 'ship', 'swimming-pool',
         'vehicle', 'person', 'wind-mill'),
        'palette':
        [(23, 181, 2), (255, 242, 0), (0, 98, 255), (255, 82, 160),
         (250, 122, 47), (227, 5, 5), (199, 15, 255), (15, 255, 235)]
    }

    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 classwise=True,
                 classwise_lrp=True,
                 proposal_nums=(100, 300, 1500),
                 iou_thrs=None,
                 metric_items=None,
                 with_lrp=False):
        """Evaluate legacy per-image arrays in dataset order.

        Accept per-class [x1, y1, x2, y2, score] detections, (detections,
        RLE masks) tuples or a single proposal array per image. Results use
        unprefixed legacy keys. New code should use AITODMetric directly.
        Logging follows MMEngine's current logger.
        """
        from mmdet.evaluation.metrics import AITODMetric

        if len(results) != len(self):
            raise ValueError('expected one result per dataset image')
        evaluator = AITODMetric(
            ann_file=self.ann_file, metric=metric, classwise=classwise,
            classwise_lrp=classwise_lrp, with_lrp=with_lrp,
            proposal_nums=proposal_nums, iou_thrs=iou_thrs,
            metric_items=metric_items, outfile_prefix=jsonfile_prefix,
            backend_args=self.backend_args)
        evaluator.dataset_meta = self.metainfo
        # CocoDataset discards self.coco on initialization in MMDetection 3.
        # Use the IDs of the actual subset, not every ID in the source file.
        evaluator.img_ids = [
            self.get_data_info(i)['img_id'] for i in range(len(self))]
        pairs = [
            ({}, self._prediction(img_id, result))
            for img_id, result in zip(evaluator.img_ids, results)
        ]
        scores = evaluator.compute_metrics(pairs)
        for kind in ('bbox', 'segm'):
            fields = [f'{kind}_mAP{x}'
                      for x in ('', '_25', '_50', '_75', '_vt', '_t')]
            if fields[0] in scores and metric_items is None:
                scores[f'{kind}_mAP_copypaste'] = ' '.join(
                    f'{scores.get(key, -1.):.3f}' for key in fields)
        return scores

    def _prediction(self, img_id, result):
        masks = None
        if isinstance(result, tuple):
            result, masks = result
        proposals = isinstance(result, np.ndarray)
        groups = [result] if proposals else result
        if not proposals and len(groups) != len(self.metainfo['classes']):
            raise ValueError('expected one detection array per class')
        arrays = [np.asarray(group) for group in groups]
        if any(a.ndim != 2 or a.shape[1] != 5 for a in arrays):
            raise ValueError('expected arrays with shape (N, 5)')
        boxes = np.concatenate(arrays)
        pred = dict(
            img_id=img_id, bboxes=boxes[:, :4], scores=boxes[:, 4],
            labels=np.repeat(np.arange(len(arrays)), [len(a) for a in arrays]))
        if masks is not None:
            if isinstance(masks, tuple):
                masks, scores = masks
                pred['mask_scores'] = np.concatenate(scores)
            if [len(group) for group in masks] != [len(a) for a in arrays]:
                raise ValueError('expected one mask per detection')
            pred['masks'] = [mask for group in masks for mask in group]
        return pred
