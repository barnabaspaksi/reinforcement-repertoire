"""Helpers for defining tasks: finite models from transition rules, and space conversions."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import gymnasium as gym
import numpy as np

from ..core.mdp import TabularMDP


def mdp_from_rule(n_states: int, n_actions: int, rule: Callable[[int, int], Iterable[tuple[float, int, float]]],
                  *, terminal=(), gamma: float = 1.0, start: int | np.ndarray | None = None) -> TabularMDP:
    """Build arrays from `rule(s, a)`, which yields (probability, next state, reward)."""
    P = np.zeros((n_states, n_actions, n_states))
    PR = np.zeros_like(P)
    mask = np.zeros(n_states, bool)
    mask[list(terminal)] = True
    for s in np.flatnonzero(~mask):
        for a in range(n_actions):
            for p, s2, r in rule(int(s), a):
                P[s, a, s2] += p
                PR[s, a, s2] += p * r
    R = np.divide(PR, P, out=np.zeros_like(P), where=P > 0)
    if isinstance(start, (int, np.integer)):
        start = np.eye(n_states)[start]
    return TabularMDP(P, R, mask, gamma, start)


class FlattenDiscrete(gym.ObservationWrapper):
    """Tuple or MultiDiscrete of discrete components -> a single Discrete index (row-major)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        space = env.observation_space
        sizes = [s.n for s in space.spaces] if isinstance(space, gym.spaces.Tuple) else space.nvec
        self.sizes = tuple(int(n) for n in sizes)
        self.observation_space = gym.spaces.Discrete(int(np.prod(self.sizes)))

    def observation(self, obs):
        return int(np.ravel_multi_index(tuple(int(o) for o in obs), self.sizes))


class Binning(gym.ObservationWrapper):
    """Box observations -> Discrete, by an equal grid of `bins` cells per dimension between `low` and `high`.

    The result is generally not Markov, so tabular guarantees do not carry over (S&B §17.3).
    """

    def __init__(self, env: gym.Env, low, high, bins):
        super().__init__(env)
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.bins = np.broadcast_to(bins, self.low.shape).astype(int)
        self.observation_space = gym.spaces.Discrete(int(np.prod(self.bins)))

    def observation(self, obs):
        cell = ((np.asarray(obs) - self.low) / (self.high - self.low) * self.bins).astype(int)
        return int(np.ravel_multi_index(tuple(np.clip(cell, 0, self.bins - 1)), self.bins))


class DiscreteActions(gym.ActionWrapper):
    """Offer `n` evenly spaced values of a one-dimensional Box action."""

    def __init__(self, env: gym.Env, n: int = 5):
        super().__init__(env)
        space = env.action_space
        self.levels = np.linspace(space.low, space.high, n).astype(space.dtype)
        self.action_space = gym.spaces.Discrete(n)

    def action(self, a):
        return self.levels[int(a)]
