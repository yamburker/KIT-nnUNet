# KIT for ultrasound video segmentation

[中文说明](README_zh.md) · [Training and pretraining](docs/TRAINING.md) · [Release checks](docs/VALIDATION.md) · [License](LICENSE)

KIT jointly segments a target lesion and the visible needle in pre-puncture ultrasound video. This repository contains the full Kalman-inspired Temporal (KIT) module, the video U-Net, two nnU-Net trainers, two stages of image pretraining and a video evaluator. It uses the `nnunetv2` namespace and commands from a curated nnU-Net v2.7.0 distribution.

## Video demo

This cervical lymph node example compares the reference masks (left) with KIT’s predictions (right) at 2× speed. The lesion is shown in orange and the visible needle in green.

[![Side-by-side ultrasound video showing the needle approaching a cervical lymph node, with frame-wise Dice scores below.](docs/assets/kit-demo.webp)](https://raw.githubusercontent.com/yamburker/KIT-nnUNet/main/docs/assets/Supplementary_Video_1_Demo_2x.mp4)

[Supplementary Video 1 · Full-resolution MP4](https://raw.githubusercontent.com/yamburker/KIT-nnUNet/main/docs/assets/Supplementary_Video_1_Demo_2x.mp4) · 1080p · 11.5 s · 9.2 MiB

**Display edit.** A false-positive lesion overlay in the upper-left corner of the prediction panel was manually removed for this demo. All Dice scores shown were computed from the unedited predictions over the full image.

## Choose a checkpoint

We provide two trained KIT models for joint lesion and needle segmentation in ultrasound videos.

| Model | Initialization | Params | Checkpoint |
|:------|:---------------|:------:|:----------:|
| KIT-Scratch | Random | 17.68M | [Download](https://github.com/yamburker/KIT-nnUNet/releases/download/v1.0.0/KIT-scratch-v1.0.0.zip) |
| KIT-Pretrained | Ultrasound pretraining | 17.68M | [Download](https://github.com/yamburker/KIT-nnUNet/releases/download/v1.0.0/KIT-pretrained-v1.0.0.zip) |

Both checkpoints are ready for inference.

Extract the downloaded archive into the repository root
before running inference.

## Quick start

Use a clean Python 3.10+ environment. Install a suitable PyTorch build for your hardware first. This package already includes the nnU-Net code it needs. Installing another distribution of `nnunetv2` in this environment can shadow the KIT trainers.

```bash
# Run inside KIT-nnUNet after extracting the source archive.
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# For a separate weights download, unpack it here. Skip this for the combined bundle.
unzip -n ../KIT-pretrained-v1.0.0.zip
python -m nnunetv2.verify_kit models/pretrained
```

The verifier checks SHA-256 digests, loads the state strictly and runs a short CPU forward pass. To use the other model, unpack `KIT-scratch-v1.0.0.zip` and use `models/scratch`. Each model folder contains `MODEL_CARD.md`, `model.json`, `dataset.json`, `plans.json` and `fold_0/checkpoint_best.pth`.

### Predict

Put one grayscale video per `.nii.gz` in `imagesTs/`, for example `imagesTs/clip001_0000.nii.gz`. With SimpleITK, the scalar array has shape `[T,H,W]` in chronological order. Use unit spacing on all axes for this representation. Labels use `0` for background, `1` for lesion and `2` for visible needle. See the [data guide](docs/TRAINING.md#video-data) for an example.

```bash
nnUNetv2_predict_from_modelfolder -m models/pretrained -f 0 \
  -chk checkpoint_best.pth -i imagesTs -o outputs/pretrained --disable_tta -npp 0 -nps 0
```

Append `-device cpu` for CPU prediction. The two zero worker counts enable sequential preprocessing and export. Omit both flags for multiprocessing on a supported host. The output file `outputs/pretrained/clip001.nii.gz` holds a single class index per pixel. The example disables all mirroring, including time reversal. The model resets its temporal state in each sliding window. Inference across a long clip therefore uses overlapping windows, each with its own context.

### Evaluate against masks

Pair `imagesTs/clip001_0000.nii.gz` with `labelsTs/clip001.nii.gz` under the same test root. Every reference mask must have the same geometry and frame order as its input.

```bash
kit-evaluate --model models/pretrained --test-dataset-root /data/usgp-test \
  --cohort Internal --disable-tta --save-segmentations \
  --table-aggregation video_macro --std-ddof 0 --output outputs/eval-pretrained
```

Use `--cohort External` and a separate data and output directory for a second cohort. Add `--device cpu` if needed. The evaluator writes per-frame and per-video CSV files, `video_segmentation_summary.json` and `table3_row.tex`. It reports DSC and IoU for both targets and frame-wise skeleton clDice for the needle. The example weights videos equally and reports population standard deviations. Both-empty frame/class pairs are skipped by default. A one-sided miss or false positive scores zero. Missing annotations require explicit handling before evaluation.

## Architecture and training

The network takes `[B,1,T,H,W]` and produces logits `[B,3,T,H,W]`. Frames share 2D convolutions. At E5–E7, KIT aligns the previous state, corrects it using the current observation and fuses it with the spatial feature. The corrected features at E5 and E6 feed both the next encoder stage and their decoder skip. E7 supplies the bottleneck. Both trainers share the same KIT widths (32, 64, 128), displacement limits (4, 3, 2 feature pixels) and loss (CE + foreground Dice + 0.2 × needle soft-clDice).

| Task | Implementation |
|---|---|
| Read the recurrent update | [KIT module](nnunetv2/nets/kit.py) |
| Inspect the encoder and skips | [KIT U-Net](nnunetv2/nets/kit_unet.py) |
| Train either model | [Trainers](nnunetv2/training/nnUNetTrainer/nnUNetTrainerKIT.py) · [Training guide](docs/TRAINING.md) |
| Inspect the objective | [Needle loss](nnunetv2/training/loss/needle_cldice.py) |
| Pretrain on images | [Masked reconstruction](nnunetv2/pretraining/train_ssl.py) · [Binary segmentation](nnunetv2/pretraining/train_spatial.py) · [Transfer](nnunetv2/pretraining/transfer.py) |
| Evaluate video predictions | [Evaluator](nnunetv2/evaluation/kit_video.py) |

Run `python -m unittest discover -s tests -v` for synthetic tests. Training videos, patient-level splits, image collections and intermediate pretraining checkpoints are separate from this release.

## Scope and attribution

The task assumes mutually exclusive target and visible-needle regions before puncture. A needle mask alone does not establish tip location or navigation accuracy. These software checks do not establish clinical safety or performance on new sites and devices.

The KIT code and both released weight sets are licensed under [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and the [original nnU-Net license](LICENSE-nnUNet). Data rights and third-party dependencies are separate.

When using nnU-Net, please cite Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 18, 203–211 (2021). The upstream repository is [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet).
