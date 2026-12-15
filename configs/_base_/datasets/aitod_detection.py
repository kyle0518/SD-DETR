# AI-TOD v1. The v2 configuration overrides only the annotation files.
# Explicitly select classic MMEngine config syntax even in relocatable venvs.
_base_ = []
import os  # noqa: E402

dataset_type = 'AITODDataset'
data_root = os.path.join(
    os.path.expanduser(os.getenv('AITOD_DATA_ROOT') or 'data/aitod'), '')

# Some releases store both splits in trainval/. Never mix their annotations.
train_dir = 'train/'
val_dir = 'val/'
if os.path.isdir(os.path.join(data_root, 'trainval')):
    if not os.path.isdir(os.path.join(data_root, 'train')):
        train_dir = 'trainval/'
    if not os.path.isdir(os.path.join(data_root, 'val')):
        val_dir = 'trainval/'


# Preserve existing filenames when both layouts are present. The official
# archives use version suffixes. Never substitute a v1 split for v2.
def _annotation(version, split):
    prefix = 'aitod' if version == 1 else 'aitodv2'
    legacy = f'annotations/{prefix}_{split}.json'
    archive = f'annotations/aitod_{split}_v{version}.json'
    if (not os.path.isfile(os.path.join(data_root, legacy))
            and os.path.isfile(os.path.join(data_root, archive))):
        return archive
    return legacy


v1_annotations = {s: _annotation(1, s) for s in ('train', 'val', 'test')}
v2_annotations = {s: _annotation(2, s) for s in ('train', 'val', 'test')}

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=v1_annotations['train'],
        data_prefix=dict(img=train_dir),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=v1_annotations['val'],
        data_prefix=dict(img=val_dir),
        test_mode=True,
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=v1_annotations['test'],
        data_prefix=dict(img='test/'),
        test_mode=True,
        pipeline=test_pipeline))
val_evaluator = dict(
    type='AITODMetric',
    ann_file=data_root + v1_annotations['val'],
    proposal_nums=(100, 300, 1500),
    metric=['bbox'],
    format_only=False)
test_evaluator = dict(
    type='AITODMetric',
    ann_file=data_root + v1_annotations['test'],
    proposal_nums=(100, 300, 1500),
    metric=['bbox'],
    format_only=False)
