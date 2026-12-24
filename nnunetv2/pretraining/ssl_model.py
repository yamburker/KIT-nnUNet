"""CNN masked reconstruction using the seven-stage spatial encoder."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from nnunetv2.nets.blocks import DoubleConv2D, Down2D

FEATURES = (32, 64, 128, 256, 320, 320, 320)
STAGES = ('inc', 'down1', 'down2', 'down3', 'down4', 'down5', 'down6')


class SpatialEncoder(nn.Module):
    def __init__(self, features=FEATURES):
        super().__init__()
        if len(features) != 7 or any(c <= 0 for c in features):
            raise ValueError('Exactly seven positive feature widths are required')
        self.features = tuple(features)
        self.inc = DoubleConv2D(1, features[0])
        for i in range(1, 7):
            setattr(self, f'down{i}', Down2D(features[i - 1], features[i]))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or any(s % 64 for s in x.shape[-2:]):
            raise ValueError('Expected [B,1,H,W], H/W divisible by 64')
        for name in STAGES:
            x = getattr(self, name)(x)
        return x


class MaskedReconstruction(nn.Module):
    def __init__(self, features=FEATURES, decoder_width=64):
        super().__init__()
        self.encoder = SpatialEncoder(features)
        # No U-Net skip connections: all reconstruction gradients traverse E7.
        layers = [nn.Conv2d(features[-1], decoder_width, 1), nn.GELU()]
        for _ in range(6):
            layers += [nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                       nn.Conv2d(decoder_width, decoder_width, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(decoder_width, 1, 1)]
        self.reconstruction_head = nn.Sequential(*layers)

    def forward(self, image, mask):
        return self.reconstruction_head(self.encoder(image.masked_fill(mask.bool(), 0)))


def block_mask(valid, block_size=32, ratio=0.6, generator=None):
    """Mask a fixed fraction of non-padding blocks, keeping visible blocks."""
    b, _, h, w = valid.shape
    if not 0 < ratio < 1 or block_size <= 0 or h % block_size or w % block_size:
        raise ValueError('Mask ratio must be (0,1), block size must divide image size')
    occupied = F.avg_pool2d(valid, block_size).flatten(1) > 0
    low = torch.zeros_like(occupied, dtype=valid.dtype)
    for i in range(b):
        indices = occupied[i].nonzero().flatten()
        if len(indices) < 2:
            raise ValueError('Need at least two non-padding blocks')
        count = min(len(indices) - 1, max(1, round(len(indices) * ratio)))
        order = torch.randperm(len(indices), device=valid.device, generator=generator)
        low[i, indices[order[:count]]] = 1
    return low.reshape(b, 1, h // block_size, w // block_size).repeat_interleave(
        block_size, -2).repeat_interleave(block_size, -1)


def masked_l1(prediction, target, mask, valid):
    weight = mask * valid
    count = weight.sum(dim=(1, 2, 3))
    if torch.any(count <= 0):
        raise ValueError('Every image needs masked non-padding pixels')
    # FP32 loss even under mixed precision; padding never contributes.
    return (((prediction.float() - target.float()).abs() * weight).sum(
        dim=(1, 2, 3)) / count).mean()
