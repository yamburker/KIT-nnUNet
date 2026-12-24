# Release verification

The following mechanical checks were run for v1.0.0 on CPU using synthetic inputs. They test packaging and data flow. They do not estimate model accuracy.

| Check | Observed result |
|---|---|
| Weight export | For each model, all 143 state tensors matched the corresponding training snapshot exactly. Each exported model has 17,678,092 finite FP32 parameters. |
| Forward comparison | For each model, the original and released implementations produced identical logits on the same synthetic input of shape `[1,1,3,256,256]`. Maximum absolute difference was zero. |
| Unit tests | 14 tests passed, covering trainer discovery, pretraining, spatial transfer, needle supervision, metric edge cases and file handling. |
| Image pretraining | Masked reconstruction and one binary segmentation epoch completed on toy images. The pretrained video trainer copied 90 encoder and decoder tensors. |
| Video training | Each trainer completed a forward pass, backward pass and optimizer update on a reduced synthetic batch. The pretrained trainer restored a full local checkpoint without a second image transfer. |
| Inference | The wheel's model-folder command produced a `[3,128,140]` NIfTI mask for each model, matching the synthetic input extent. Sequential preprocessing and export were used. |
| Evaluation | Both models completed the synthetic video evaluation and table export workflow. |

The test environment used Python 3.10, PyTorch 2.8.0, NumPy 2.2.6, SimpleITK 2.5.3, SciPy 1.15.3, scikit-image 0.25.2, dynamic-network-architectures 0.4.3, acvl-utils 0.2.6, batchgenerators 0.25.1 and batchgeneratorsv2 0.3.2. See `pyproject.toml` for installation requirements.

## Checks you can repeat

```bash
python -m unittest discover -s tests -v
python -m nnunetv2.verify_kit models/scratch models/pretrained
```

The first command uses synthetic images. The second requires the two release archives and checks their configuration files, digests, parameter count and a CPU forward pass. For a single download, pass only that folder. Comparing the exported tensors to private training snapshots requires the originals.

If worker startup fails on Windows, use `-npp 0 -nps 0` with `nnUNetv2_predict_from_modelfolder` as shown in the [quick start](../README.md#predict). The release checks did not cover GPU training, full-length optimization or clinical validation.
