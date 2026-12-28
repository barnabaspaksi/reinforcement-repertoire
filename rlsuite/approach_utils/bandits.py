"""Adapter from the start/step/end protocol to bandits: choose an arm, then learn from its reward."""

from __future__ import annotations

import numpy as np

from ..core.agent import Agent
from .online import _discrete
from .policies import argmax


class BanditAgent(Agent):
    """Subclasses implement `_choose(obs)` and `_learn(obs, a, r)`. `t` counts plays, `N` counts plays per arm.

    There is no state transition to learn, so termination and truncation need no treatment.
    """

    def __init__(self, k: int, *, seed: int | None = None):
        self.k, self.t = k, 0
        self.N = np.zeros(k, np.int64)
        self.Q = np.zeros(k)
        self.rng = np.random.default_rng(seed)

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(_discrete(env.action_space, "action"), **kwargs)

    def _choose(self, obs) -> int:
        raise NotImplementedError

    def _learn(self, obs, a: int, r: float) -> None:
        raise NotImplementedError

    def start(self, obs):
        self._obs, self._a = obs, self._choose(obs)
        return self._a

    def step(self, reward, obs):
        self.end(reward, obs, False)
        return self.start(obs)

    def end(self, reward, obs, terminated):
        self.t += 1
        self.N[self._a] += 1
        self._learn(self._obs, self._a, reward)

    def act(self, obs):
        return argmax(self.Q, self.rng)
