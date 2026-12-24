"""Motion-aligned prediction, observation correction and gated spatial fusion."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .blocks import make_group_norm


class KITSequence(nn.Module):
    """Causal feature alignment followed by a learned state update."""

    def __init__(
        self,
        channels: int,
        max_displacement: float,
        use_alignment: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.max_displacement = float(max_displacement)
        self.use_alignment = use_alignment

        motion_channels = 3 * channels + 1
        self.flow_head = nn.Sequential(
            nn.Conv2d(
                motion_channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            make_group_norm(channels),
            nn.LeakyReLU(negative_slope=1e-2, inplace=False),
            nn.Conv2d(
                channels,
                2,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
        )
        self.gain_head = nn.Sequential(
            nn.Conv2d(
                motion_channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            make_group_norm(channels),
            nn.LeakyReLU(negative_slope=1e-2, inplace=False),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=True,
            ),
        )

        # Start from zero motion. The update then initially behaves as a
        # same-location prediction-observation filter.
        nn.init.zeros_(self.flow_head[-1].weight)
        nn.init.zeros_(self.flow_head[-1].bias)

    @staticmethod
    def feature_correlation(
        previous: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        previous = F.normalize(previous, dim=1, eps=1e-6)
        current = F.normalize(current, dim=1, eps=1e-6)
        return (previous * current).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)

    @staticmethod
    def warp_state(
        state: torch.Tensor,
        flow_pixels: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, height, width = state.shape
        dtype = state.dtype
        device = state.device

        y_coordinates = torch.linspace(
            -1.0,
            1.0,
            height,
            dtype=dtype,
            device=device,
        )
        x_coordinates = torch.linspace(
            -1.0,
            1.0,
            width,
            dtype=dtype,
            device=device,
        )
        grid_y, grid_x = torch.meshgrid(
            y_coordinates,
            x_coordinates,
            indexing="ij",
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)
        base_grid = base_grid.unsqueeze(0).expand(batch_size, -1, -1, -1)

        x_scale = 2.0 / max(width - 1, 1)
        y_scale = 2.0 / max(height - 1, 1)
        normalized_flow = torch.stack(
            [
                flow_pixels[:, 0] * x_scale,
                flow_pixels[:, 1] * y_scale,
            ],
            dim=-1,
        )
        sampling_grid = base_grid + normalized_flow
        return F.grid_sample(
            state,
            sampling_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(
        self,
        observations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if observations.ndim != 5:
            raise ValueError(
                f"Expected [B,T,C,H,W], got {tuple(observations.shape)}"
            )

        batch_size, sequence_length, channels, _, _ = observations.shape
        if channels != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, got {channels}"
            )
        if sequence_length < 1:
            raise ValueError("Temporal sequence length must be at least one")

        original_dtype = observations.dtype
        with torch.autocast(
            device_type=observations.device.type,
            enabled=False,
        ):
            observations = observations.float()
            state = observations[:, 0]
            previous_observation = observations[:, 0]
            states = [state]
            correlations = [
                state.new_ones(batch_size, 1, state.shape[2], state.shape[3])
            ]

            for time_index in range(1, sequence_length):
                current_observation = observations[:, time_index]
                difference = torch.abs(
                    current_observation - previous_observation
                )
                correlation = self.feature_correlation(
                    previous_observation,
                    current_observation,
                )
                motion_input = torch.cat(
                    [
                        previous_observation,
                        current_observation,
                        difference,
                        correlation,
                    ],
                    dim=1,
                )

                if self.use_alignment:
                    flow = (
                        torch.tanh(self.flow_head(motion_input))
                        * self.max_displacement
                    )
                    predicted_state = self.warp_state(state, flow)
                else:
                    predicted_state = state

                innovation = current_observation - predicted_state
                gain_input = torch.cat(
                    [
                        current_observation,
                        predicted_state,
                        torch.abs(innovation),
                        correlation,
                    ],
                    dim=1,
                )
                update_gain = torch.sigmoid(self.gain_head(gain_input))
                state = predicted_state + update_gain * innovation

                states.append(state)
                correlations.append(correlation)
                previous_observation = current_observation

            state_sequence = torch.stack(states, dim=1)
            correlation_sequence = torch.stack(correlations, dim=1)

        return (
            state_sequence.to(dtype=original_dtype),
            correlation_sequence.to(dtype=original_dtype),
        )


class KIT(nn.Module):
    """Project, track, and safely inject one temporal encoder scale."""

    def __init__(
        self,
        spatial_channels: int,
        state_channels: int,
        max_displacement: float,
        use_alignment: bool = True,
    ):
        super().__init__()
        self.spatial_channels = spatial_channels
        self.state_channels = state_channels

        self.observation_projection = nn.Sequential(
            nn.Conv2d(
                spatial_channels,
                state_channels,
                kernel_size=1,
                bias=False,
            ),
            make_group_norm(state_channels),
            nn.LeakyReLU(negative_slope=1e-2, inplace=False),
        )
        self.temporal_model = KITSequence(
            channels=state_channels,
            max_displacement=max_displacement,
            use_alignment=use_alignment,
        )
        self.state_projection = nn.Conv2d(
            state_channels,
            spatial_channels,
            kernel_size=1,
            bias=False,
        )
        self.reliability_gate = nn.Conv2d(
            2 * spatial_channels + 1,
            spatial_channels,
            kernel_size=1,
            bias=True,
        )

        # ReZero-style initialization makes the complete network exactly
        # frame-wise at initialization while retaining a learnable correction.
        self.raw_temporal_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, feature_sequence: torch.Tensor) -> torch.Tensor:
        if feature_sequence.ndim != 5:
            raise ValueError(
                f"Expected [B,T,C,H,W], got {tuple(feature_sequence.shape)}"
            )

        batch_size, sequence_length, channels, height, width = (
            feature_sequence.shape
        )
        if channels != self.spatial_channels:
            raise ValueError(
                f"Expected {self.spatial_channels} channels, got {channels}"
            )

        flattened_features = feature_sequence.reshape(
            batch_size * sequence_length,
            channels,
            height,
            width,
        )
        observations = self.observation_projection(
            flattened_features
        ).reshape(
            batch_size,
            sequence_length,
            self.state_channels,
            height,
            width,
        )
        states, correlations = self.temporal_model(observations)
        flattened_states = states.reshape(
            batch_size * sequence_length,
            self.state_channels,
            height,
            width,
        )
        correction = self.state_projection(flattened_states)
        flattened_correlation = correlations.reshape(
            batch_size * sequence_length,
            1,
            height,
            width,
        )
        reliability = torch.sigmoid(
            self.reliability_gate(
                torch.cat(
                    [
                        flattened_features,
                        correction,
                        flattened_correlation,
                    ],
                    dim=1,
                )
            )
        )
        temporal_scale = torch.tanh(self.raw_temporal_scale)
        enhanced = (
            flattened_features
            + temporal_scale * reliability * correction
        )
        return enhanced.reshape(
            batch_size,
            sequence_length,
            channels,
            height,
            width,
        )
