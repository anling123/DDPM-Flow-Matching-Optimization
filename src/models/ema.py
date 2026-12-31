"""Exponential Moving Average (EMA) of model parameters for stochastic optimization variance reduction."""

from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn


class EMA:
    """Polyak-Ruppert / exponential moving average wrapper for PyTorch modules."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(eff_decay).add_(v.detach(), alpha=1.0 - eff_decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def make_eval_model(self, model: nn.Module) -> nn.Module:
        eval_model = copy.deepcopy(model)
        eval_model.load_state_dict(self.shadow, strict=True)
        eval_model.eval()
        return eval_model

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, torch.Tensor], device: torch.device) -> None:
        self.shadow = {k: v.to(device) for k, v in state.items()}
