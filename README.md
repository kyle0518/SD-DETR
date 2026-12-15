# SD-DETR · Tiny object detection in aerial images

Official implementation of **A Transformer-Based Framework for Tiny Object Detection** (APSIPA ASC 2023), by Yi-Kai Liao, Gong-Si Lin and Mei-Chen Yeh. Train and evaluate an eight-class detector on AI-TOD or AI-TOD-v2, or run it on your own images. The model uses a Swin Transformer backbone and Deformable DETR. The NWD configurations replace the IoU regression loss with normalized Gaussian Wasserstein distance.

This repository includes the modified [MMDetection](https://github.com/open-mmlab/mmdetection) 3.0.0 source. **The dataset and trained SD-DETR weights are not included.** Start with the [CPU smoke test](#run-without-a-dataset-or-gpu) to verify the entire pipeline before setting up a training run.

## Install

Use an isolated **Python 3.10** environment. The CPU instructions target Linux x86-64 and require Git, GCC, Python headers and an OpenCV-compatible system library such as Ubuntu's `libgl1`. Run the examples in Bash from the repository root.

```sh
git clone https://github.com/kyle0518/SD-DETR.git sd-detr
cd sd-detr
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/sd-detr.txt
```

Install **one** compatible PyTorch, TorchVision and MMCV combination. For CPU:

```sh
python -m pip install torch==2.0.0+cpu torchvision==0.15.1+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=mmcv mmcv==2.0.1 \
  -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0.0/index.html
```

For GPU training, use a **separate environment** and replace those two commands with matching [PyTorch/TorchVision CUDA wheels](https://pytorch.org/get-started/previous-versions/) and the [MMCV build](https://mmcv.readthedocs.io/en/v2.0.1/get_started/installation.html) for that exact PyTorch/CUDA pair. Do not install `mmcv-lite` or a second copy of `mmdet`. The original project reported Ubuntu 22.04, Tesla V100, CUDA 12.1, GCC 11.3, PyTorch 2.0.0, TorchVision 0.15.1 and MMCV 2.0.1. That is a historical environment, not a guarantee that every combination has prebuilt wheels.

Finish the installation for either environment:

```sh
python -m pip install --no-build-isolation \
  'git+https://github.com/jwwangchn/cocoapi-aitod.git@44a230ae5197cb89bf9e5e62f313cac3ad30c7af#subdirectory=aitodpycocotools'
python -m pip install --no-build-isolation -e .
python -m pip check
python -c "import torch, mmcv.ops, mmdet; print(torch.__version__, mmdet.__version__, torch.cuda.is_available())"
```

The CPU example should report `2.0.0+cpu 3.0.0 False`. The AI-TOD evaluation extension needs NumPy and Cython during compilation. Keep [the pinned versions](requirements/sd-detr.txt): it uses `np.float`, which disappeared in NumPy 1.24. If importing `mmcv.ops` fails, check your **installed** PyTorch build and MMCV wheel before training.

## Run without a dataset or GPU

```sh
python tools/smoke_aitod.py --work-dir work_dirs/smoke
```

Choose a **new or empty** directory, or omit `--work-dir` for automatic cleanup. This creates synthetic train, validation and test images with eight boxes each. It checks the annotations, takes one real training step with the two-stage NWD model, validates, reloads the checkpoint and checks both evaluation splits. The final message starts with `PASS: one training step`.

- `work_dirs/smoke/smoke.py` is the resolved test config: 96 × 96 inputs, 20 queries, no pretrained download. The original backbone and transformer are used.
- `train/epoch_1.pth` inside that directory is a roughly 153 MiB model checkpoint without optimizer state. It is for checking the pipeline, **not** for useful detections or resuming a real run.
- `predictions.bbox.json` contains 20 predictions for the synthetic test image. The smoke test checks finite loss, gradient norm, coordinates, scores and aggregate mAP. Empty size groups may have unavailable metrics.

Preview the same checkpoint on one image:

```sh
S=work_dirs/smoke
python demo/image_demo.py "$S/fixture/test/test.png" "$S/smoke.py" \
  --weights "$S/train/epoch_1.pth" --device cpu --out-dir "$S/preview"
```

Inspect `preview/vis/test.png` and `preview/preds/test.json`. A blank overlay after one step is normal. For meaningful inference, replace the input with an image or directory, the config with its original training config, and the checkpoint with trained weights. Set `--device cuda:0` for GPU or `--pred-score-thr 0.3` to change the visualization threshold.

## Prepare AI-TOD

Obtain [AI-TOD images and annotations](https://huggingface.co/datasets/jwwangchn/AI-TOD) or the [AI-TOD-v2 annotations](https://chasel-tsui.github.io/AI-TOD-v2/) under their respective terms. The versions share images, **not labels**. Extract the files so every COCO `file_name` resolves relative to its split directory.

```text
data/aitod/
├── annotations/
│   ├── aitod_train_v2.json
│   └── aitod_val_v2.json
├── trainval/                 # or separate train/ and val/
└── test/                     # optional for training and validation
```

A split's own directory takes precedence over `trainval/`. Both the original project names (`aitodv2_train.json`, `aitod_train.json`) and the archive names (`aitod_train_v2.json`, `aitod_train_v1.json`) work, with `val` or `test` substituted as appropriate. Original project names take precedence. **The [public v2 release](https://github.com/Chasel-Tsui/mmdet-aitod) provides train and validation labels only.** Use `--split val` below, not v1 test labels under a v2 filename.

```sh
CFG=configs/SOD/AITODv2_SD-DETR_2stages_NWD_60e.py
export AITOD_DATA_ROOT="$PWD/data/aitod"  # or another extracted dataset root
python tools/check_aitod.py "$CFG"
python tools/check_aitod.py "$CFG" --splits val --decode
```

The checker reports image, box and class counts, label files and image paths. By default it checks `train val` for broken paths, duplicate IDs, unknown references, invalid boxes, missing crowd flags and category order. `--decode` also reads the pixels and verifies dimensions. Add `--splits train val test` only when all three splits are annotated.

The expected category order is `airplane`, `bridge`, `storage-tank`, `ship`, `swimming-pool`, `vehicle`, `person`, `wind-mill`. Do not reorder categories without updating class mappings.

## Train or resume

Pick **one** training command after setting `CFG` and `AITOD_DATA_ROOT` above:

```sh
# Single GPU, using the configured learning rate
python tools/train.py "$CFG" --work-dir work_dirs/sd-v2

# Eight GPUs on one host
bash tools/dist_train.sh "$CFG" 8 --work-dir work_dirs/sd-v2-8gpu

# Resume the latest regular checkpoint in the same work directory
python tools/train.py "$CFG" --work-dir work_dirs/sd-v2 --resume
```

The default two-stage NWD config uses 800 × 800 resizing with aspect ratio preserved, 1,500 queries, two images per GPU, AdamW at `0.0002` and a decay at epoch 40. Validation and checkpoints are scheduled every five epochs. The first run downloads **backbone** weights, not a pretrained detector.

| Option | Effect |
| --- | --- |
| `--auto-scale-lr` | Opt in to linear scaling by total batch size / 32. With one GPU and two images per step, the base rate becomes `0.0000125`. Off by default. |
| `--cfg-options train_dataloader.batch_size=1` | Reduce per-GPU batch size if memory is tight. |
| `--cfg-options model.backbone.init_cfg=None` | Skip backbone initialization from the network and train from scratch. This changes the experiment. |
| `--cfg-options model.backbone.init_cfg.checkpoint=/path/to/swin.pth` | Initialize from a matching local Swin checkpoint instead. |
| `--amp` | Request mixed precision on supported GPUs. Check numerical stability on the target hardware. |

Other [SD-DETR recipes](configs/SOD) cover v1/v2, one- and two-stage variants and a GIoU comparison. For reproducibility, inspect the resolved config saved in the work directory. Historical filenames ending in `50e` actually configure **60 epochs**. The historical `10levels` file has ten level embedding slots but feeds **four** feature maps to attention. These settings are preserved for compatibility, not presented as a ten-scale comparison.

## Evaluate and export

Use a checkpoint matching the model config. This example evaluates **validation**, not a held-out test split:

```sh
CKPT=work_dirs/sd-v2/epoch_60.pth
python tools/test.py "$CFG" "$CKPT" --split val --work-dir work_dirs/sd-val \
  --cfg-options test_evaluator.classwise=True \
  test_evaluator.outfile_prefix=work_dirs/sd-val/detections
```

The evaluation loop selects the validation loader and evaluator **before** applying `test_*` overrides. Inspect `work_dirs/sd-val/detections.bbox.json` for COCO records (`image_id`, `category_id`, `bbox` as `[x,y,width,height]` in pixels, `score`). Without an output prefix, regular box evaluation runs in memory. Use `--out results.pkl` for MMDetection prediction objects instead. Load only trusted config, checkpoint and pickle files.

For an **annotated test split**, verify paths first. Omit `--split` to keep the original test behavior:

```sh
python tools/check_aitod.py "$CFG" --splits test
python tools/test.py "$CFG" "$CKPT" --work-dir work_dirs/sd-test
# Distributed alternative:
bash tools/dist_test.sh "$CFG" "$CKPT" 8 --work-dir work_dirs/sd-test-8gpu
```

Read `coco/bbox_mAP` as mean AP at IoU 0.50 through 0.95. `_50` and `_75` are individual thresholds; `_vt`, `_t`, `_s`, `_m` cover very tiny through medium objects. Higher AP is better; lower oLRP is better. A value of `-1` or an undefined class threshold means that statistic was unavailable, not zero accuracy. AP at 0.25 is outside the default threshold range.

**Evaluation compatibility:** the AI-TOD configs now use limits `(100, 300, 1500)` to match the detector's maximum output. Older configs inherited a 1,000-detection cap. For a like-for-like comparison, add `--cfg-options 'test_evaluator.proposal_nums=(100,300,1000)'` to evaluation, or override `val_evaluator.proposal_nums` during training. Always record the split, label version, checkpoint and cap alongside a score.

## Verify changes

```sh
python -m unittest discover -s tests -p test_sd_detr.py -v
python tools/smoke_aitod.py
```

The focused suite covers the six project configs, both directory layouts, annotation validation, loss values and gradients, half precision, empty predictions, proposal limits, the legacy dataset evaluator and JSON export. The CPU smoke test is a functional check; it does not reproduce the paper's accuracy, GPU performance or distributed training. For a contribution, include a regression test and the exact config, command and environment. Avoid committing datasets, generated logs or checkpoints.

See [MMDetection's user guides](https://mmdetection.readthedocs.io/en/v3.0.0/user_guides/index.html) for the underlying runner and [the repository license](LICENSE) for source terms. The AI-TOD evaluator comes from [cocoapi-aitod](https://github.com/jwwangchn/cocoapi-aitod); see the [NWD paper](https://arxiv.org/abs/2110.13389) for the loss.

## Citation

```BibTeX
@inproceedings{SD-DETR,
    title={A Transformer-Based Framework for Tiny Object Detection},
    author={Yi-Kai Liao, Gong-Si Lin and Mei-Chen Yeh},
    booktitle={Asia Pacific Signal and Information Processing Association Annual Summit and Conference},
    year={2023},
}
```
