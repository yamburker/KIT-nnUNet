"""KIT training from scratch and two-stage spatial fine-tuning."""
from __future__ import annotations

from copy import deepcopy
import os
import random
import math
from pathlib import Path
import numpy as np
import torch

from nnunetv2.nets.kit_unet import KITUNet
from nnunetv2.pretraining.transfer import load_spatial_checkpoint
from nnunetv2.training.loss.needle_cldice import WithNeedleClDice, check_labels
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

FIXED_PATCH_SIZE = [16, 256, 256]
FIXED_BATCH_SIZE = 6
FIXED_NUM_EPOCHS = 1000
FEATURES = (32, 64, 128, 256, 320, 320, 320)


class nnUNetTrainerKIT(nnUNetTrainer):
    """Train KIT on video patches with full-resolution frame supervision."""
    widths = (32, 64, 128)

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        patched_plans = deepcopy(plans)

        configurations = patched_plans.get("configurations")
        if not isinstance(configurations, dict):
            raise KeyError("plans does not contain a configurations dictionary")
        if configuration not in configurations:
            raise KeyError(
                f"Configuration {configuration!r} is missing from plans; "
                f"available={list(configurations)}"
            )

        configurations[configuration]["patch_size"] = FIXED_PATCH_SIZE.copy()
        configurations[configuration]["batch_size"] = FIXED_BATCH_SIZE

        super().__init__(
            patched_plans,
            configuration,
            fold,
            dataset_json,
            device,
        )

        self.initial_lr = 0.01
        self.num_epochs = FIXED_NUM_EPOCHS
        self.enable_deep_supervision = False
        self.oversample_foreground_percent = 0.66
        self.probabilistic_oversampling = True

        actual_patch = list(self.configuration_manager.patch_size)
        actual_batch = int(self.configuration_manager.batch_size)
        if actual_patch != FIXED_PATCH_SIZE:
            raise RuntimeError(
                f"Patch-size override failed: expected {FIXED_PATCH_SIZE}, "
                f"got {actual_patch}"
            )
        if actual_batch != FIXED_BATCH_SIZE:
            raise RuntimeError(
                f"Batch-size override failed: expected {FIXED_BATCH_SIZE}, "
                f"got {actual_batch}"
            )

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return KITUNet(num_input_channels, num_output_channels, features=FEATURES,
                       temporal_hidden=cls.widths, max_displacement=(4., 3., 2.),
                       use_alignment=True, propagate_temporal=True, use_checkpointing=True)

    def set_deep_supervision_enabled(self, enabled):
        self.enable_deep_supervision = False

    def initialize(self) -> None:
        # Optional, explicit initialization seed; does not promise deterministic
        # multiprocessing augmentation or CUDA grid_sample backward.
        seed_text = os.environ.get("NNUNET_SEED")
        self.experiment_seed = None
        if seed_text is not None:
            seed = int(seed_text)
            if not 0 <= seed < 2**32:
                raise ValueError("NNUNET_SEED must be in [0, 2**32)")
            self.experiment_seed = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            self.print_to_log_file(f"Training random seed = {seed}")
        super().initialize()

    def _build_loss(self):
        check_labels(self.dataset_json["labels"])
        if self.label_manager.has_regions or self.enable_deep_supervision:
            raise ValueError("KIT expects exclusive class labels and one full-resolution output")
        return WithNeedleClDice(super()._build_loss(), self.label_manager.ignore_label, weight=0.2)

    def _check_loss(self, result, phase):
        if not math.isfinite(float(result["loss"])):
            message = f"Nonfinite {phase} loss at epoch {self.current_epoch}"
            self.print_to_log_file(message)
            raise FloatingPointError(message)
        return result

    def train_step(self, batch):
        return self._check_loss(super().train_step(batch), "training")

    def validation_step(self, batch):
        return self._check_loss(super().validation_step(batch), "validation")

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(f"KIT E5-E7 | CE + Dice + 0.2 needle soft-clDice | widths={self.widths} | patch={FIXED_PATCH_SIZE} "
                               f"batch={self.batch_size} epochs={self.num_epochs} lr={self.initial_lr}")



class nnUNetTrainerKITPretrained(nnUNetTrainerKIT):
    """Start from the final supervised image encoder AND decoder. KIT and head stay random."""

    def load_checkpoint(self, filename_or_checkpoint):
        result = super().load_checkpoint(filename_or_checkpoint)
        self._restored = True
        return result

    def on_train_start(self):
        if not self.was_initialized:
            self.initialize()
        if getattr(self, "_restored", False):
            self.print_to_log_file("Resuming the full video checkpoint, skipping spatial transfer.")
        elif not getattr(self, "_spatial_loaded", False):
            path = os.environ.get("KIT_SPATIAL_CHECKPOINT")
            if not path:
                raise RuntimeError("Set KIT_SPATIAL_CHECKPOINT to the completed stage2_latest.pt")
            report = load_spatial_checkpoint(self.network, Path(path))
            self._spatial_loaded = True
            self.print_to_log_file(f"Loaded spatial encoder and decoder: {report}")
        super().on_train_start()
