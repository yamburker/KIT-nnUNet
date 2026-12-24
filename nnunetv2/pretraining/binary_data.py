import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

SOURCES = ("busbra", "busi", "liver", "tn3k")
RESAMPLE = getattr(Image, "Resampling", Image)


def open_pair(root, case):
    with Image.open(root / "imagesTr" / (case + "_0000.png")) as src:
        gray = src.convert("L")
    with Image.open(root / "labelsTr" / (case + ".png")) as src:
        label = np.array(src)
    if label.ndim == 3 and label.shape[-1] == 3 and np.all(label == label[..., :1]):
        label = label[..., 0]
    if label.shape != (gray.height, gray.width) or not np.all((label == 0) | (label == 1)):
        raise ValueError(f"{case}: expected aligned single-channel 0/1 mask; shape={label.shape}, values={np.unique(label)[:16]}")
    return gray, label.astype(np.uint8, copy=False)


def inventory(root, split_file, fold):
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8-sig"))
    if metadata["labels"] != {"background": 0, "foreground": 1} or metadata["file_ending"] != ".png":
        raise ValueError("Expected single-channel binary PNG schema")
    image_files = list((root / "imagesTr").glob("*.png"))
    cases = {p.name[:-9] for p in image_files if p.name.endswith("_0000.png")}
    labels = {p.stem for p in (root / "labelsTr").glob("*.png")}
    if cases != labels or len(cases) != len(image_files) or len(cases) != metadata["numTraining"]:
        raise ValueError(f"806 image/label/count mismatch; images-only={sorted(cases-labels)[:6]}, labels-only={sorted(labels-cases)[:6]}")
    case_source = {c: c.split("_", 1)[0].lower() for c in cases}
    if set(case_source.values()) != set(SOURCES):
        raise ValueError(f"Unexpected 806 source prefixes: {sorted(set(case_source.values()))}")
    if split_file:
        splits = json.loads(Path(split_file).read_text(encoding="utf-8-sig"))
        if isinstance(splits, dict):
            # A prior run records membership after removal of cross-split duplicates.
            tr = set(splits["train"]) | set(splits["excluded_train_duplicates_of_val"])
            va = set(splits["val"])
            policy = f"Reused prior 806 split: {Path(split_file).resolve()}"
        else:
            if not 0 <= fold < len(splits):
                raise ValueError(f"806 fold {fold} is outside splits file")
            chosen = splits[fold]
            tr, va = set(chosen["train"]), set(chosen["val"])
            policy = f"Existing 806 split, fold {fold}: {Path(split_file).resolve()}"
        if tr & va or tr | va != cases or not tr or not va:
            raise ValueError("806 split must partition these case IDs into disjoint train and val sets")
    else:
        va = {c for c, source in case_source.items() if source == "busi"}
        tr = cases - va
        policy = "No 806 splits file found: entire BUSI source held out for validation"
    print(f"Checking all {len(cases)} raw pairs. {policy}", flush=True)
    digest = hashlib.sha256()
    hashes = {}
    for c in sorted(cases):
        gray, mask = open_pair(root, c)
        h = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        hashes[c] = h
        digest.update((c + "/" + h + "/" + hashlib.sha256(mask.tobytes()).hexdigest() + "\n").encode())
    valid_hashes = {hashes[c] for c in va}
    overlap = {c for c in tr if hashes[c] in valid_hashes}
    tr -= overlap  # Retain the validation set and exclude exact image copies in training.
    if not tr:
        raise ValueError("No training cases left after cross-split duplicate removal")
    report = {"policy": policy, "dataset_sha256": digest.hexdigest(), "train": sorted(tr), "val": sorted(va),
              "excluded_train_duplicates_of_val": sorted(overlap),
              "train_by_source": dict(Counter(case_source[c] for c in tr)),
              "val_by_source": dict(Counter(case_source[c] for c in va))}
    print("Training:", report["train_by_source"], "Validation:", report["val_by_source"],
          "Removed overlapping train images:", len(overlap), flush=True)
    return report


class Pairs(Dataset):
    def __init__(self, root, ids, train, size=256):
        self.root, self.ids, self.train, self.size = root, ids, train, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        case = self.ids[index]
        gray, mask = open_pair(self.root, case)
        seg = Image.fromarray(mask)
        if self.train and torch.rand(()).item() < 0.5:
            gray, seg = ImageOps.mirror(gray), ImageOps.mirror(seg)
        scale = self.size / max(gray.size)
        w, h = (max(1, round(x * scale)) for x in gray.size)
        pixels = np.asarray(gray.resize((w, h), RESAMPLE.BILINEAR), dtype=np.float32)
        pixels = (pixels - pixels.mean()) / max(1e-6, float(pixels.std()))
        # -1 padding is excluded from both Dice and cross-entropy.
        x = torch.zeros(1, self.size, self.size)
        y = torch.full((self.size, self.size), -1, dtype=torch.long)
        t, l = (self.size - h) // 2, (self.size - w) // 2
        x[0, t:t+h, l:l+w] = torch.from_numpy(pixels)
        y[t:t+h, l:l+w] = torch.from_numpy(np.array(seg.resize((w, h), RESAMPLE.NEAREST), dtype=np.int64))
        return x, y, case.split("_", 1)[0].lower()
