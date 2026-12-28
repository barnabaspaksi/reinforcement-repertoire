"""Options: temporally extended actions (S&B §17.2; Sutton, Precup & Singh, 1999)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    """policy(s) -> action; termination(s) -> probability of stopping on arrival in s; initiation(s) -> bool."""

    policy: Callable[[int], int]
    termination: Callable[[int], float]
    initiation: Callable[[int], bool] = lambda s: True
    name: str = ""


def primitive_options(n_actions: int) -> list[Option]:
    """Each action as an option that lasts one step; with only these, option methods reduce to Q-learning."""
    return [Option(lambda s, a=a: a, lambda s: 1.0, name=f"action {a}") for a in range(n_actions)]
