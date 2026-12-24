"""Supervised 806 binary segmentation; single GPU; resume at an epoch boundary."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .spatial_optim import make_optimizer
from .transfer import (
    STAGES, encoder_export, load_encoder, sha256_file,
)
from nnunetv2.nets.blocks import SpatialUNet
from .binary_data import Pairs, inventory


def save_pt(obj, path):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def dice_ce(logits, target):
    logits = logits.float()
    ce = F.cross_entropy(logits, target, ignore_index=-1)
    pred = logits.softmax(1)[:, 1] * (target >= 0)
    fg = (target == 1).float()
    dice = (2 * (pred * fg).sum() + 1e-5) / (pred.sum() + fg.sum() + 1e-5)
    return ce + 1 - dice


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    counts = {}
    for images, target, sources in loader:
        target = target.to(device)
        pred = (model(images.to(device).unsqueeze(2)).squeeze(2).argmax(1) == 1) & (target >= 0)
        fg = target == 1
        hits = (pred & fg).sum((1, 2)).tolist()
        totals = (pred.long() + fg.long()).sum((1, 2)).tolist()
        for source, hit, total in zip(sources, hits, totals):
            group = counts.setdefault(source, [0, 0])
            group[0] += hit
            group[1] += total
    scores = {s: (2 * hit / n if n else None) for s, (hit, n) in counts.items()}
    finite = [d for d in scores.values() if d is not None]
    if not finite:
        raise ValueError("No evaluable validation foreground")
    return sum(finite) / len(finite), scores


def train(args):
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Invalid training budget or worker count")
    if not math.isfinite(args.encoder_lr) or args.encoder_lr <= 0:
        raise ValueError("Expected a finite, positive Stage 2 encoder LR")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = args.out.resolve()
    latest = out / "stage2_latest.pt"
    if args.resume and not latest.is_file():
        raise FileNotFoundError(latest)
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory or stage2-resume: {out}")
    split = inventory(args.data, args.splits, args.fold)
    train_data = Pairs(args.data, split["train"], True)
    val_data = Pairs(args.data, split["val"], False)
    common = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, shuffle=False, **common)
    recipe = dict(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, workers=args.workers,
                  device_type=device.type, split_sha256=hashlib.sha256(
                      json.dumps([split["train"], split["val"], split["dataset_sha256"]]).encode()).hexdigest(),
                  size=256, encoder_lr=args.encoder_lr, decoder_lr=0.01, exponent=0.9)
    torch.manual_seed(args.seed)
    model = SpatialUNet(1, 2)
    state = None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Resume recipe, source images or 806 split changed")
        parent = state["stage1"]
        if args.stage1 and sha256_file(args.stage1) != parent["sha256"]:
            raise ValueError("Explicit Stage 1 file differs from the original run")
        model.load_state_dict(state["model"], strict=True)
    else:
        if not args.stage1:
            raise ValueError("Provide --stage1 encoder_latest.pt for a fresh run")
        parent = load_encoder(model, args.stage1)
        meta = parent["metadata"]
        if meta.get("stage") in ("supervised_binary", "supervised_806_C") or meta.get("step", 0) <= 0:
            raise ValueError("Expected an OpenUS Stage 1 encoder with completed optimizer steps")
        print(f"OpenUS: {parent['checkpoint']} epoch={meta.get('epoch')}/{meta.get('epochs')} "
              f"step={meta.get('step')} complete={meta.get('complete')}", flush=True)
        if not meta.get("complete"):
            print("WARNING: the selected OpenUS export is from an incomplete pretraining run.", flush=True)
    model.to(device)
    optimizer, scheduler = make_optimizer(model, args.epochs)
    # Apply the requested encoder rate while leaving the decoder rate fixed.
    encoder_index = next(i for i, g in enumerate(optimizer.param_groups) if g["group_name"] == "encoder")
    scheduler.base_lrs[encoder_index] = args.encoder_lr
    scheduler.step(0)
    print(f"Stage 2 initial LR: encoder={args.encoder_lr:g}, decoder/head={recipe['decoder_lr']:g}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, score = 0, None, -1.0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, score, best = state["next_epoch"], state["best_score"], state["best_encoder"]
        del state
    out.mkdir(parents=True, exist_ok=True)
    def save_training_state(next_epoch):
        save_pt(dict(recipe=recipe, stage1=parent, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict(), next_epoch=next_epoch, best_score=score, best_encoder=best), latest)

    if not args.resume:
        save_training_state(0)
    (out / "split806.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"recipe": recipe, "stage1": parent}, indent=2), encoding="utf-8")
    for epoch in range(start, args.epochs):
        epoch_seed = args.seed + epoch
        torch.manual_seed(epoch_seed)
        train_loader = DataLoader(train_data, shuffle=True, generator=torch.Generator().manual_seed(epoch_seed), **common)
        model.train()
        scheduler.step(epoch)
        total = 0.0
        for i, (images, target, _) in enumerate(train_loader, start=1):
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images.unsqueeze(2)).squeeze(2)
                loss = dice_ce(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch+1}, batch {i}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * images.size(0)
            if i == 1 or i % 100 == 0:
                print(f"Epoch {epoch+1}/{args.epochs}, batch {i}/{len(train_loader)}, loss={loss.item():.4f}", flush=True)
        val, by_source = validate(model, val_loader, device)
        event = dict(epoch=epoch+1, loss=total/len(train_data), val_macro_source_dice=val,
                     dice_by_source=by_source, lr=scheduler.get_last_lr())
        if val > score:
            score = val
            blocks = torch.nn.ModuleDict({stage: getattr(model, stage) for stage in STAGES})
            best = encoder_export(blocks, {"stage": "supervised_binary", "epoch": epoch+1,
                                  "val_dice": val, "dice_by_source": by_source,
                                  "stage1_sha256": parent["sha256"], "recipe": recipe})
            best["encoder"] = {k: v.detach().to("cpu", copy=True) for k, v in best["encoder"].items()}
        print(json.dumps(event), flush=True)
        # One record per completed epoch, idempotent on restart.
        history = out / "epochs"
        history.mkdir(exist_ok=True)
        (history / f"{epoch+1:04}.json").write_text(json.dumps(event), encoding="utf-8")
        save_training_state(epoch+1)
    save_pt(best, out / "encoder_best.pt")
    print(f"Full spatial model for KIT: {latest} | Best encoder epoch={best['metadata']['epoch']}, Dice={score:.4f}", flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--encoder-lr", type=float, default=0.002)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    train(make_parser().parse_args())
