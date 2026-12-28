"""PyTorch helpers for the deep algorithms. Import only from modules that need torch."""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
import torch
from torch import nn


def mlp(sizes: list[int], activation=nn.ReLU, out_gain: float | None = None) -> nn.Sequential:
    """Fully connected network. `out_gain` sets an orthogonal initialisation with that gain in the last layer."""
    layers: list[nn.Module] = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        linear = nn.Linear(m, n)
        last = i == len(sizes) - 2
        if out_gain is not None:
            nn.init.orthogonal_(linear.weight, out_gain if last else np.sqrt(2.0))
            nn.init.zeros_(linear.bias)
        layers += [linear] if last else [linear, activation()]
    return nn.Sequential(*layers)


class ObsEncoder:
    """Flattens any Gymnasium observation (one-hot for Discrete) into a float32 vector of length `n`."""

    def __init__(self, space: gym.Space):
        self.space, self.n = space, gym.spaces.flatdim(space)

    def __call__(self, obs) -> np.ndarray:
        return np.asarray(gym.spaces.flatten(self.space, obs), np.float32).reshape(-1)


def tensor(x, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def frozen_copy(net: nn.Module) -> nn.Module:
    """A target network: same weights, no gradients."""
    target = copy.deepcopy(net)
    for p in target.parameters():
        p.requires_grad_(False)
    return target


@torch.no_grad()
def polyak(target: nn.Module, net: nn.Module, tau: float) -> None:
    """target <- (1 - tau) target + tau net."""
    for t, p in zip(target.parameters(), net.parameters()):
        t.lerp_(p, tau)


def seed_torch(seed: int | None) -> torch.Generator:
    """Networks are initialised from the global generator, so it is seeded too; sampling uses the returned one."""
    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        torch.manual_seed(seed)
        generator.manual_seed(seed)
    return generator
