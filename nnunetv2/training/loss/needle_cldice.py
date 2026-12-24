"""Needle-specific soft-clDice. Morphology is 2D and evaluated per positive frame."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def check_labels(labels):
    """Allow generic class names, reject contradictory names or region encoding."""
    classes = {k: v for k, v in labels.items() if k != "ignore"}
    if (any(type(v) is not int for v in classes.values()) or
            sorted(classes.values()) != [0, 1, 2] or labels.get("ignore") in (0, 1, 2)):
        raise ValueError(f"Expected scalar labels 0=background, 1=lesion, 2=needle. Got {labels}")
    for name, idx in classes.items():
        key = name.lower()
        if ("needle" in key or "针" in key) and idx != 2:
            raise ValueError(f"Check needle ID in dataset.json: {labels}")
        if any(s in key for s in ("lesion", "tumor", "tumour", "病灶")) and idx != 1:
            raise ValueError(f"Check lesion ID in dataset.json: {labels}")


def soft_skeleton_2d(x, iterations=10):
    """Differentiable 2D skeleton, following Shit et al., CVPR 2021."""
    skel = torch.zeros_like(x)
    for _ in range(iterations + 1):
        vertical = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
        horizontal = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
        eroded = torch.minimum(vertical, horizontal)
        opened = F.max_pool2d(eroded, 3, 1, 1)
        ridge = (x - opened).clamp_min(0)
        skel = skel + (ridge * (1 - skel)).clamp_min(0)
        x = eroded
    return skel


def _frame_loss(logits, truth, valid):
    """Sum over a chunk of needle-positive frames. All morphology is FP32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        prob = logits.float().softmax(1)[:, 2:3] * valid
        truth = truth.float()
        pred_skel = soft_skeleton_2d(prob) * valid
        gold_skel = soft_skeleton_2d(truth) * valid
        axes = (1, 2, 3)
        precision = ((pred_skel * truth).sum(axes) + 1.) / (pred_skel.sum(axes) + 1.)
        sensitivity = ((gold_skel * prob).sum(axes) + 1.) / (gold_skel.sum(axes) + 1.)
        score = 2. * precision * sensitivity / (precision + sensitivity).clamp_min(1e-8)
        return (1. - score).sum()


def needle_soft_cldice(logits, target, ignore_label=None, chunk_size=16):
    """Mean over visible-needle frames, excluding empty frames only here."""
    if (logits.ndim != 5 or logits.shape[1] != 3 or
            target.shape != (logits.shape[0], 1, *logits.shape[2:])):
        raise ValueError("Expected [B,3,T,H,W] and [B,1,T,H,W]")
    labels = target[:, 0]
    b_idx, t_idx = (labels == 2).flatten(2).any(-1).nonzero(as_tuple=True)
    # Keep an autograd path even if no frames in this batch contain a needle.
    total = logits[:, :0].float().sum()
    for start in range(0, b_idx.numel(), chunk_size):
        idx = slice(start, start + chunk_size)
        b, t = b_idx[idx], t_idx[idx]
        frames = logits[b, :, t]
        y = labels[b, t].unsqueeze(1)
        valid = y != ignore_label if ignore_label is not None else torch.ones_like(y, dtype=torch.bool)
        args = (frames, y == 2, valid)
        if torch.is_grad_enabled() and frames.requires_grad:
            total = total + checkpoint(_frame_loss, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            total = total + _frame_loss(*args)
    count = total.new_tensor(float(b_idx.numel()))
    world = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        world = torch.distributed.get_world_size()
    return total * world / count.clamp_min(1.)


class WithNeedleClDice(nn.Module):
    def __init__(self, base, ignore_label, weight=0.2):
        super().__init__()
        self.base, self.ignore_label, self.weight = base, ignore_label, weight

    def forward(self, logits, target):
        return self.base(logits, target) + self.weight * needle_soft_cldice(
            logits, target, self.ignore_label)
