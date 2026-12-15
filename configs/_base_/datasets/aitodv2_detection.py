_base_ = ['./aitod_detection.py']

train_dataloader = dict(
    dataset=dict(ann_file=_base_.v2_annotations['train']))
val_dataloader = dict(
    dataset=dict(ann_file=_base_.v2_annotations['val']))
test_dataloader = dict(
    dataset=dict(ann_file=_base_.v2_annotations['test']))

val_evaluator = dict(
    ann_file=_base_.data_root + _base_.v2_annotations['val'])
test_evaluator = dict(
    ann_file=_base_.data_root + _base_.v2_annotations['test'])
