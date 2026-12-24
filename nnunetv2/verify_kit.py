"""Verify release files and run a short CPU clip through the public KIT model."""
import argparse
from pathlib import Path
import json

import torch

from nnunetv2.nets.kit_unet import KITUNet
from nnunetv2.pretraining.transfer import sha256_file


def verify(folder):
    manifest = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if manifest.get("variant") not in ("scratch", "pretrained"):
        raise ValueError("Unknown KIT release")
    for filename in ("dataset.json", "plans.json", "fold_0/checkpoint_best.pth"):
        actual = sha256_file(folder / filename)
        if actual != manifest["sha256"][filename]:
            raise ValueError(f"Checksum mismatch: {filename}")
    artifact = torch.load(folder / "fold_0/checkpoint_best.pth", weights_only=True, map_location="cpu")
    if set(artifact) != {"network_weights", "trainer_name", "init_args", "inference_allowed_mirroring_axes"}:
        raise ValueError("Unexpected checkpoint fields")
    trainer = "nnUNetTrainerKIT" + ("Pretrained" if manifest["variant"] == "pretrained" else "")
    if artifact["trainer_name"] != trainer or artifact["init_args"]["configuration"] != "3d_fullres":
        raise ValueError("Incorrect trainer or configuration")
    net = KITUNet(1, 3).eval()
    net.load_state_dict(artifact["network_weights"], strict=True)
    if sum(p.numel() for p in net.parameters()) != 17_678_092:
        raise ValueError("Unexpected KIT model size")
    if not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("Nonfinite parameters")
    clip = torch.randn(1, 1, 3, 128, 128, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        pred = net(clip)
        if pred.shape != (1, 3, 3, 128, 128) or not torch.isfinite(pred).all():
            raise ValueError("KIT forward check failed")
    print(f"PASS {trainer} | SHA256 | 17,678,092 parameters | logits {tuple(pred.shape)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for folder in args.folders:
        verify(folder)


if __name__ == "__main__":
    main()
