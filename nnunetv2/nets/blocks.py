"""Shared 2D building blocks and video tensor layout."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(channels, max_groups)
    while groups > 1 and channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class DoubleConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.LeakyReLU(negative_slope=1e-2, inplace=False),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.LeakyReLU(negative_slope=1e-2, inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv2D(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up2D(nn.Module):
    def __init__(
        self,
        decoder_channels: int,
        skip_channels: int,
        out_channels: int,
    ):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            decoder_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv2D(out_channels + skip_channels, out_channels)

    def forward(
        self,
        decoder_feature: torch.Tensor,
        skip_feature: torch.Tensor,
    ) -> torch.Tensor:
        decoder_feature = self.up(decoder_feature)
        if decoder_feature.shape[2:] != skip_feature.shape[2:]:
            decoder_feature = F.interpolate(
                decoder_feature,
                size=skip_feature.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        return self.conv(torch.cat([skip_feature, decoder_feature], dim=1))


class SpatialBackbone(nn.Module):
    """Build the spatial layers used by KIT and preserve their state-dict keys."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        features: Sequence[int] = (32, 64, 128, 256, 320, 320, 320),
    ) -> None:
        super().__init__()
        if len(features) != 7:
            raise ValueError("features must contain exactly seven stages")
        if any(int(channel) <= 0 for channel in features):
            raise ValueError(f"all feature channels must be positive: {features}")

        c1, c2, c3, c4, c5, c6, c7 = [int(i) for i in features]
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.features = (c1, c2, c3, c4, c5, c6, c7)

        self.inc = DoubleConv2D(self.in_channels, c1)
        self.down1 = Down2D(c1, c2)
        self.down2 = Down2D(c2, c3)
        self.down3 = Down2D(c3, c4)
        self.down4 = Down2D(c4, c5)
        self.down5 = Down2D(c5, c6)
        self.down6 = Down2D(c6, c7)

        self.up6 = Up2D(c7, c6, c6)
        self.up5 = Up2D(c6, c5, c5)
        self.up4 = Up2D(c5, c4, c4)
        self.up3 = Up2D(c4, c3, c3)
        self.up2 = Up2D(c3, c2, c2)
        self.up1 = Up2D(c2, c1, c1)
        self.segmentation_head = nn.Conv2d(c1, self.num_classes, kernel_size=1)

    def video_to_frame_batch(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int]:
        if x.ndim != 5:
            raise ValueError(
                f"Expected nnU-Net input [B,C,T,H,W], got {tuple(x.shape)}"
            )
        batch_size, channels, sequence_length, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} image channels, got {channels}"
            )
        if height % 64 or width % 64:
            raise ValueError(
                "KIT requires H and W divisible by 64 for six downsamplings; "
                f"got H={height}, W={width}"
            )

        frames = (
            x.permute(0, 2, 1, 3, 4)
            .contiguous()
            .reshape(batch_size * sequence_length, channels, height, width)
        )
        return frames, batch_size, sequence_length

    @staticmethod
    def frame_logits_to_video(
        logits: torch.Tensor,
        batch_size: int,
        sequence_length: int,
    ) -> torch.Tensor:
        _, classes, height, width = logits.shape
        return (
            logits.reshape(
                batch_size,
                sequence_length,
                classes,
                height,
                width,
            )
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )


class SpatialUNet(SpatialBackbone):
    """Frame-wise image network for the supervised binary transfer stage."""

    def forward(self, x):
        current, batch, frames = self.video_to_frame_batch(x)
        current = self.inc(current)
        skips = []
        for level in range(1, 7):
            skips.append(current)
            current = getattr(self, f"down{level}")(current)
        for level in range(6, 0, -1):
            current = getattr(self, f"up{level}")(current, skips.pop())
        return self.frame_logits_to_video(self.segmentation_head(current), batch, frames)
