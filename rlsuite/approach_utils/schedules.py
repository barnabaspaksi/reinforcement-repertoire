"""Step-size and exploration schedules.

Tabular step sizes are indexed by the visit count of the updated entry. The Robbins-Monro conditions
sum alpha_n = inf, sum alpha_n^2 < inf (S&B eq. 2.7) give convergence with probability one; a constant
alpha gives tracking instead, with a steady-state error of order alpha.

    1/n        satisfies both and is optimal for averaging, but it is slow for bootstrapped targets: Q-learning
               with alpha = 1/n can need time polynomial in 1/eps with exponent 1/(1-gamma)
               (Even-Dar & Mansour, 2003).
    1/n^w      with w in (1/2, 1) forgets poor initial estimates faster and allows Polyak-Ruppert averaging.
    constant   for nonstationary problems, and for control, where the policy keeps changing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

Schedule = Callable[[int], float]


@dataclass(frozen=True)
class Constant:
    value: float

    def __call__(self, n: int) -> float:
        return self.value


@dataclass(frozen=True)
class Power:
    """scale / n^power, never below `floor`. power=1 gives the sample average."""

    scale: float = 1.0
    power: float = 1.0
    floor: float = 0.0

    def __call__(self, n: int) -> float:
        return max(self.scale / max(n, 1) ** self.power, self.floor)


@dataclass(frozen=True)
class Linear:
    """Interpolate from `start` to `end` over `steps`, then stay at `end`."""

    start: float
    end: float
    steps: int

    def __call__(self, n: int) -> float:
        return self.start + (self.end - self.start) * min(1.0, n / self.steps)


@dataclass(frozen=True)
class Exponential:
    start: float
    decay: float
    floor: float = 0.0

    def __call__(self, n: int) -> float:
        return max(self.start * self.decay**n, self.floor)


def as_schedule(x: float | str | Schedule) -> Schedule:
    """Accept a number (constant), the string "1/n" (sample average), or any callable of the count."""
    if x == "1/n":
        return Power()
    return x if callable(x) else Constant(float(x))
