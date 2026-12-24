# Training KIT

[English overview](../README.md) · [中文说明](../README_zh.md)

Both trainers optimize the same video model. For scratch training, follow the video preparation and scratch sections. For pretrained initialization, also run the two image stages, then start video fine-tuning. The commands give a runnable recipe using your own authorized data. They do not reconstruct the private training manifests, patient splits or random augmentation history.

## Video data

Use a clean installation of this repository and a separate working directory. The examples use Bash on a single GPU. Adapt the path to a writable location outside the source tree.

```bash
export WORK="$HOME/kit-work"
export nnUNet_raw="$WORK/nnUNet_raw"
export nnUNet_preprocessed="$WORK/nnUNet_preprocessed"
export nnUNet_results="$WORK/nnUNet_results"
export nnUNet_compile=false
export NNUNET_SEED=42
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
```

Arrange one chronological grayscale clip and one aligned integer label sequence per case.

```text
nnUNet_raw/Dataset501_USGP/
├── dataset.json
├── imagesTr/
│   ├── clip001_0000.nii.gz
│   └── clip002_0000.nii.gz
├── labelsTr/
│   ├── clip001.nii.gz
│   └── clip002.nii.gz
├── imagesTs/         optional, held-out videos
└── labelsTs/         optional, held-out references
```

Minimal `dataset.json` for the two example training cases is shown below. Set `numTraining` to the actual number of cases in `imagesTr`, including the validation pool. Use a sufficiently large training pool or a custom split.

```json
{
  "channel_names": {"0": "US"},
  "labels": {"background": 0, "lesion": 1, "needle": 2},
  "numTraining": 2,
  "file_ending": ".nii.gz"
}
```

Here is an example for aligned NumPy arrays. Loading or converting the source videos is dataset-specific. A frame with no visible needle can have zero needle pixels. Check missing annotations separately.

```python
from pathlib import Path
import numpy as np
import SimpleITK as sitk

def write_case(folder, case, frames, labels):
    folder = Path(folder)
    assert frames.ndim == 3 and frames.shape == labels.shape  # T, H, W
    assert np.isfinite(frames).all() and np.isin(labels, [0, 1, 2]).all()
    for subdir in ("imagesTr", "labelsTr"):
        (folder / subdir).mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(frames.astype(np.float32), isVector=False)
    image.SetSpacing((1.0, 1.0, 1.0))
    mask = sitk.GetImageFromArray(labels.astype(np.uint8), isVector=False)
    mask.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "imagesTr" / f"{case}_0000.nii.gz"))
    sitk.WriteImage(mask, str(folder / "labelsTr" / f"{case}.nii.gz"))
```

The first SimpleITK array axis represents time. Unit spacing encodes the sampling convention and carries no physical calibration. Before training, confirm that `transpose_forward` is `[0,1,2]` and `3d_fullres` spacing is `[1,1,1]`. A planner that reorders or resamples time changes the video task. The configuration name `3d_fullres` supplies nnU-Net's windowing and preprocessing. KIT's learned spatial convolutions are 2D.

```bash
nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres --verify_dataset_integrity
python - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["nnUNet_preprocessed"]) / "Dataset501_USGP" / "nnUNetPlans.json"
plan = json.loads(p.read_text())
assert plan["transpose_forward"] == [0, 1, 2]
assert plan["configurations"]["3d_fullres"]["spacing"] == [1, 1, 1]
PY
```

Before the first run, put your patient-grouped `splits_final.json` under `$nnUNet_preprocessed/Dataset501_USGP/`. Format for fold 0 is `[{"train":["clip001"],"val":["clip002"]}]` using case IDs without channel suffixes. Keep all clips from a given patient in the same partition. Automatic case-level splitting cannot enforce this for multiple clips per patient. Leave internal and external test videos out of pretraining, training and model selection.

## Scratch training

```bash
nnUNetv2_train 501 3d_fullres 0 -p nnUNetPlans -tr nnUNetTrainerKIT
```

Both trainers use a clip size of 16 × 256 × 256, batch size 6, 1,000 epochs, SGD with Nesterov momentum 0.99, initial learning rate 0.01, polynomial decay, weight decay 0.00003 and probabilistic foreground oversampling of 0.66. Deep supervision is disabled. The seed sets the initial Python, NumPy and PyTorch random states. Multiprocess augmentation and CUDA execution may still vary.

The full-resolution objective combines cross-entropy, foreground soft Dice and 0.2 times the soft-clDice loss on the needle channel. Only frames with reference needle pixels contribute to that last term. Frames without a needle still contribute to CE and Dice. The evaluator computes the separate hard-mask clDice metric.

## Pretrained initialization

### 1. Masked image reconstruction

Prepare a curated image-only folder, with one subdirectory per source. Exclude masks, visualizations and test data. Exact grayscale duplicate removal cannot detect patient overlap. The manifest directory must be new and outside the image root. Keep manifests private.

```bash
export IMAGES="$WORK/openus-images"
export INDEX="$WORK/image-index"
export SSL="$WORK/stage1"
python -m nnunetv2.pretraining.prepare_manifest --root "$IMAGES" --out "$INDEX"
python -m nnunetv2.pretraining.train_ssl \
  --root "$IMAGES" --manifest "$INDEX/train.jsonl" --out "$SSL" \
  --epochs 50 --batch-size 8 --lr 1e-4 --sampling source_sqrt \
  --mask-ratio 0.6 --mask-block 32
```

The encoder output is `encoder_latest.pt`. To resume an interrupted run, repeat the training command with `--resume "$SSL/checkpoint_latest.pt"`. Keep the same input manifest and recipe.

### 2. Supervised spatial segmentation

The Dataset806 loader expects four source prefixes, `busi_`, `busbra_`, `liver_` and `tn3k_`. Put pairs such as `imagesTr/busi_001_0000.png` and `labelsTr/busi_001.png` under `$BINARY`. Masks must contain integer values 0 and 1. Provide `dataset.json` with `{"labels":{"background":0,"foreground":1},"file_ending":".png","numTraining":4}`, replacing 4 with the number of pairs. For a different set of sources adapt [binary_data.py](../nnunetv2/pretraining/binary_data.py) and its split policy explicitly.

```bash
export BINARY="$WORK/Dataset806"
export STAGE2="$WORK/stage2"
python -m nnunetv2.pretraining.train_spatial \
  --data "$BINARY" --out "$STAGE2" --stage1 "$SSL/encoder_latest.pt" \
  --epochs 100 --encoder-lr 0.002 --batch-size 8 --seed 42
```

For a predefined split, append `--splits "$BINARY/splits_final.json" --fold 0`. Without it, BUSI is held out for validation. The loader excludes exact train duplicates of validation images. Stage 2 starts the decoder and binary head at learning rate 0.01. Append `--resume` to resume the same run at an epoch boundary.

### 3. Fine-tune on USGP videos

```bash
export KIT_SPATIAL_CHECKPOINT="$STAGE2/stage2_latest.pt"
nnUNetv2_train 501 3d_fullres 0 -p nnUNetPlans -tr nnUNetTrainerKITPretrained
```

The input to this trainer is the **completed final binary model**. The transfer code checks both provenance and tensor shapes, then copies the encoder and decoder from the same epoch (90 tensors, 15,725,952 parameters). The binary head is discarded. KIT and the three-class video head start with random weights. All parameters remain trainable. `encoder_best.pt` alone lacks decoder weights. A released `checkpoint_best.pth` is already a trained video model and cannot serve as this input.

## Resume and evaluate

For a local interrupted video run, repeat its original training command with `--c`. Resume requires the full local training checkpoint and the same results directory. Restoring a full video checkpoint skips image transfer. The public inference files omit optimizer and training state.

For a new trained model, pass the directory **above** `fold_0` as the model path.

```bash
MODEL="$nnUNet_results/Dataset501_USGP/nnUNetTrainerKIT__nnUNetPlans__3d_fullres"
kit-evaluate --model "$MODEL" --fold 0 --checkpoint checkpoint_best.pth \
  --test-dataset-root "$nnUNet_raw/Dataset501_USGP" \
  --cohort Internal --disable-tta --output "$WORK/eval-scratch"
```

Use `nnUNetTrainerKITPretrained` in the directory name for the other trainer. Keep logs, case-level predictions, manifests, raw archives and full local training checkpoints outside the public repository.
