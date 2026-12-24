"""Seven-stage video segmentation network. Each clip starts a fresh state."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .blocks import SpatialBackbone
from .kit import KIT


class KITUNet(SpatialBackbone):
    """E5 and E6 feed both skip and encoder paths. E7 is the bottleneck."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        features: Sequence[int] = (32, 64, 128, 256, 320, 320, 320),
        temporal_hidden: Sequence[int] = (32, 64, 128),
        max_displacement: Sequence[float] = (4.0, 3.0, 2.0),
        use_alignment: bool = True,
        propagate_temporal: bool = True,
        use_checkpointing: bool = True,
    ) -> None:
        if len(temporal_hidden) != 3 or any(
            int(c) != c or int(c) < 1 for c in temporal_hidden
        ):
            raise ValueError("temporal_hidden must contain three positive integers for E5/E6/E7")
        if len(max_displacement) != 3 or any(
            not math.isfinite(float(d)) or float(d) < 0 for d in max_displacement
        ):
            raise ValueError("max_displacement must contain three finite nonnegative values")
        super().__init__(in_channels, num_classes, features)
        self.temporal_hidden = tuple(int(c) for c in temporal_hidden)
        self.max_displacement = tuple(float(d) for d in max_displacement)
        self.use_alignment = bool(use_alignment)
        self.propagate_temporal = bool(propagate_temporal)
        self.use_checkpointing = bool(use_checkpointing)
        for index, stage in enumerate((5, 6, 7)):
            self.add_module(
                f"temporal_e{stage}",
                KIT(
                    spatial_channels=self.features[stage - 1],
                    state_channels=self.temporal_hidden[index],
                    max_displacement=self.max_displacement[index],
                    use_alignment=self.use_alignment,
                ),
            )

    def run_block(self, block: nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(block, *inputs, use_reentrant=False)
        return block(*inputs)

    def enhance_scale(
        self,
        feature: torch.Tensor,
        enhancer: nn.Module,
        batch_size: int,
        sequence_length: int,
    ) -> torch.Tensor:
        _, channels, height, width = feature.shape
        sequence = feature.reshape(batch_size, sequence_length, channels, height, width)
        enhanced = self.run_block(enhancer, sequence)
        return enhanced.reshape(batch_size * sequence_length, channels, height, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames, batch_size, sequence_length = self.video_to_frame_batch(x)
        if batch_size < 1 or sequence_length < 1:
            raise ValueError("Batch size and temporal sequence length must be positive")

        e1 = self.run_block(self.inc, frames)
        e2 = self.run_block(self.down1, e1)
        e3 = self.run_block(self.down2, e2)
        e4 = self.run_block(self.down3, e3)

        e5_spatial = self.run_block(self.down4, e4)
        e5 = self.enhance_scale(e5_spatial, self.temporal_e5, batch_size, sequence_length)
        e6_spatial = self.run_block(
            self.down5, e5 if self.propagate_temporal else e5_spatial
        )
        e6 = self.enhance_scale(e6_spatial, self.temporal_e6, batch_size, sequence_length)
        e7_spatial = self.run_block(
            self.down6, e6 if self.propagate_temporal else e6_spatial
        )
        e7 = self.enhance_scale(e7_spatial, self.temporal_e7, batch_size, sequence_length)

        d6 = self.run_block(self.up6, e7, e6)
        d5 = self.run_block(self.up5, d6, e5)
        d4 = self.run_block(self.up4, d5, e4)
        d3 = self.run_block(self.up3, d4, e3)
        d2 = self.run_block(self.up2, d3, e2)
        d1 = self.run_block(self.up1, d2, e1)
        logits = self.segmentation_head(d1)
        return self.frame_logits_to_video(logits, batch_size, sequence_length)
