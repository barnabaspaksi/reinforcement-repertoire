"""Options: temporally extended actions (S&B §17.2; Sutton, Precup & Singh, 1999)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


def _everywhere(s) -> bool:
    return True


@dataclass(frozen=True)
class Option:
    """policy(s) -> action; termination(s) -> probability of stopping on arrival in s; initiation(s) -> bool."""

    policy: Callable[[int], int]
    termination: Callable[[int], float]
    initiation: Callable[[int], bool] = _everywhere
    name: str = ""


@dataclass(frozen=True)
class _Constant:
    value: float

    def __call__(self, s):
        return self.value


def primitive_options(n_actions: int) -> list[Option]:
    """Each action as an option that lasts one step; with only these, option methods reduce to Q-learning."""
    return [Option(_Constant(a), _Constant(1.0), name=f"action {a}") for a in range(n_actions)]
