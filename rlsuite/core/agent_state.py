"""Agent state: the seam for partial observability and automaton-structured memory (S&B §17.3).

S&B define the agent state recursively as S_{t+1} = u(S_t, A_t, O_{t+1}). Every algorithm in this package
consumes agent states, never raw observations, so a new notion of state needs only a new `StateUpdate`:

    HistoryWindow     the last k observations and actions (k-th order Markov approximation); included.
    belief state      u is the Bayes filter of a known POMDP; the result is a point on the simplex.
    reward machine    u advances a finite automaton on labels of the observation; the state is the pair
                      (observation, automaton state) and `reward` returns the machine's output.
    learned memory    u is a recurrent network or a predictive state representation.

`AgentStateWrapper` applies u inside the environment loop. It is an ordinary Gymnasium wrapper, so agents,
runner and tasks stay unchanged.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Protocol

import gymnasium as gym
import numpy as np


class StateUpdate(Protocol):
    """The state-update function u, plus an optional rewrite of the reward."""

    observation_space: gym.Space

    def reset(self, obs) -> Any:
        """Agent state after the first observation."""

    def update(self, action, obs) -> Any:
        """Agent state after taking `action` and then observing `obs`."""

    def reward(self, reward: float) -> float:
        """Reward given to the agent for the latest transition; called after `update`."""


class AgentStateWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, state_update: StateUpdate):
        super().__init__(env)
        self.state_update = state_update
        self.observation_space = state_update.observation_space

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.state_update.reset(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        state = self.state_update.update(action, obs)
        return state, self.state_update.reward(float(reward)), terminated, truncated, info


class HistoryWindow:
    """Concatenate the last `k` observations and, optionally, the one-hot actions between them.

    Works for Box observations and Discrete ones (one-hot encoded). Before the window fills, it is padded
    with zeros. The state is Markov only if the process is Markov of order k.
    """

    def __init__(self, env: gym.Env, k: int = 4, *, include_actions: bool = True):
        self.k = k
        self._obs_space = env.observation_space
        self._n_obs = gym.spaces.flatdim(env.observation_space)
        discrete = isinstance(env.action_space, gym.spaces.Discrete)
        self._n_act = int(env.action_space.n) if include_actions and discrete else 0
        size = k * self._n_obs + (k - 1) * self._n_act
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float64)

    def reset(self, obs):
        self._o = deque([np.zeros(self._n_obs)] * self.k, maxlen=self.k)
        self._a = deque([np.zeros(self._n_act)] * (self.k - 1), maxlen=self.k - 1)
        return self._push(obs)

    def update(self, action, obs):
        if self._n_act:
            self._a.append(np.eye(self._n_act)[int(action)])
        return self._push(obs)

    def reward(self, reward):
        return reward

    def _push(self, obs):
        self._o.append(np.asarray(gym.spaces.flatten(self._obs_space, obs), dtype=np.float64))
        return np.concatenate([*self._o, *self._a])
