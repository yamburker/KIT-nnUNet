from typing import Any, Dict, Optional

from torch.optim import Optimizer, SGD
from .transfer import STAGES, unwrap


class DiscriminativePolyLRScheduler:
    """Polynomial LR decay for multiple parameter groups.

    Each group keeps its own initial learning rate. nnU-Net calls ``step``
    with the current epoch, so the schedule is deterministic after resume.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        max_steps: int,
        exponent: float = 0.9,
    ) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if exponent <= 0:
            raise ValueError(f"exponent must be positive, got {exponent}")

        self.optimizer = optimizer
        self.max_steps = int(max_steps)
        self.exponent = float(exponent)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.current_step = 0

    def step(self, current_step: Optional[int] = None) -> None:
        if current_step is None:
            current_step = self.current_step + 1
        self.current_step = int(current_step)

        progress = min(max(self.current_step / self.max_steps, 0.0), 1.0)
        factor = (1.0 - progress) ** self.exponent
        for parameter_group, base_lr in zip(
            self.optimizer.param_groups,
            self.base_lrs,
        ):
            parameter_group["lr"] = base_lr * factor

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "exponent": self.exponent,
            "base_lrs": self.base_lrs,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.max_steps = int(state_dict["max_steps"])
        self.exponent = float(state_dict["exponent"])
        self.base_lrs = [float(value) for value in state_dict["base_lrs"]]
        self.current_step = int(state_dict["current_step"])
        self.step(self.current_step)


def make_optimizer(network, epochs, weight_decay=3e-5):
    network = unwrap(network)
    encoder = [p for name in STAGES for p in getattr(network, name).parameters()]
    encoder_ids = {id(p) for p in encoder}
    new = [p for p in network.parameters() if id(p) not in encoder_ids]
    if not new or not all(p.requires_grad for p in encoder + new):
        raise ValueError("Expected a trainable encoder and a trainable segmentation decoder")
    optimizer = SGD([
        {"params": encoder, "lr": 0.002, "group_name": "encoder"},
        {"params": new, "lr": 0.01, "group_name": "decoder_head"},
    ], lr=0.01, momentum=0.99, nesterov=True, weight_decay=weight_decay)
    return optimizer, DiscriminativePolyLRScheduler(optimizer, epochs, exponent=0.9)
