"""Action selection from values, and explicit policies for prediction problems."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from .schedules import Schedule, as_schedule


def sample(p: np.ndarray, rng: np.random.Generator) -> int:
    return min(int(np.searchsorted(np.cumsum(p), rng.random(), side="right")), len(p) - 1)


def argmax(q: np.ndarray, rng: np.random.Generator) -> int:
    """Greedy action with ties broken at random. `np.argmax` would bias early behaviour to action 0."""
    best = np.flatnonzero(q == q.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def epsilon_greedy(q: np.ndarray, epsilon: float) -> np.ndarray:
    """Probabilities; the greedy mass is shared equally between ties."""
    best = q == q.max()
    return epsilon / len(q) + (1.0 - epsilon) * best / best.sum()


def softmax(h: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = h / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


class Exploration(Protocol):
    """Maps action values to behaviour probabilities. `t` counts episodes from 1."""

    def probs(self, q: np.ndarray, t: int) -> np.ndarray: ...


class EpsilonGreedy:
    """epsilon-soft exploration (S&B §5.4). With epsilon_t = 1/t it is greedy in the limit with infinite
    exploration (GLIE), the condition under which Sarsa converges to q* (Singh et al., 2000)."""

    def __init__(self, epsilon: float | Schedule = 0.1):
        self.epsilon = as_schedule(epsilon)

    def probs(self, q, t):
        return epsilon_greedy(q, self.epsilon(t))


class Boltzmann:
    """Gibbs exploration. Unlike epsilon-greedy it varies smoothly with q, which avoids policy chattering
    (Bertsekas & Tsitsiklis, 1996, Ch. 6), but the temperature must match the scale of the values."""

    def __init__(self, temperature: float | Schedule = 1.0):
        self.temperature = as_schedule(temperature)

    def probs(self, q, t):
        return softmax(q, self.temperature(t))


class Policy(Protocol):
    """A fixed policy, as evaluated in prediction problems."""

    def probs(self, obs) -> np.ndarray: ...


class TablePolicy:
    """Rows of a (S, A) matrix."""

    def __init__(self, table: np.ndarray):
        self.table = np.asarray(table, float)

    def probs(self, obs):
        return self.table[int(obs)]


class UniformPolicy:
    def __init__(self, n_actions: int):
        self.p = np.full(n_actions, 1.0 / n_actions)

    def probs(self, obs):
        return self.p


class FunctionPolicy:
    """Wrap any function from observation to probability vector."""

    def __init__(self, fn: Callable[[object], np.ndarray]):
        self.fn = fn

    def probs(self, obs):
        return np.asarray(self.fn(obs), float)
