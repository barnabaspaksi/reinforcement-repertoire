"""Base classes that turn the start/step/end protocol into a one-line `_update`.

An algorithm script then contains only what distinguishes the approach. The hooks are:

    _begin()                       reset per-episode memory such as eligibility traces
    _update(s, a, r, s2, a2, done) learn from one transition; `a2` is None unless `next_action_first`
    _finish()                      called after the last update of an episode

`next_action_first = True` picks A' before the update (Sarsa); False picks it after (Q-learning).
For linear agents `s` is the feature vector x(S), and a terminal state is the zero vector, so its value is
zero without a special case.

`_select` also records b(a|s), the probability with which it chose the action. During `_update`, `self.p` is that
probability for `a` and `self.p2` the one for `a2`. Off-policy corrections need the value from the time of the
choice, because Q, and with it an epsilon-greedy behaviour, has changed since.
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

import gymnasium as gym
import numpy as np

from ..core.agent import Agent, agent_rng
from .features import FeatureMap, default_features
from .policies import EpsilonGreedy, Exploration, Policy, UniformPolicy, argmax, epsilon_greedy, sample
from .schedules import Schedule, as_schedule


class OnlineAgent(Agent):
    next_action_first = False

    def __init__(self, *, gamma: float, seed: int | None):
        self.gamma = gamma
        self.rng = agent_rng(seed)
        self.episode = 0
        self._prob = 1.0
        self.p = self.p2 = 1.0

    def _encode(self, obs):
        return obs

    def _terminal(self, obs):
        return self._encode(obs)

    def _begin(self) -> None: ...

    def _select(self, s, obs):
        raise NotImplementedError

    def _update(self, s, a, r, s2, a2, done) -> None:
        raise NotImplementedError

    def _finish(self) -> None: ...

    def start(self, obs):
        self.episode += 1
        self._begin()
        self._s = self._encode(obs)
        self._a = self._select(self._s, obs)
        self.p = self._prob
        return self._a

    def step(self, reward, obs):
        s2, a2 = self._encode(obs), None
        if self.next_action_first:
            a2 = self._select(s2, obs)
            self.p2 = self._prob
        self._update(self._s, self._a, reward, s2, a2, False)
        self._s, self._a = s2, a2 if self.next_action_first else self._select(s2, obs)
        self.p = self._prob
        return self._a

    def end(self, reward, obs, terminated):
        s2 = self._terminal(obs) if terminated else self._encode(obs)
        a2 = 0 if self.next_action_first else None
        if self.next_action_first and not terminated:
            a2 = self._select(s2, obs)
            self.p2 = self._prob
        self._update(self._s, self._a, reward, s2, a2, terminated)
        self._finish()


def _discrete(space: gym.Space, what: str) -> int:
    if not isinstance(space, gym.spaces.Discrete) or space.start != 0:
        raise ValueError(f"this algorithm needs a zero-based Discrete {what} space, got {space}. "
                         "Wrap the environment (see rlsuite.tasks.task_utils) or use a function-approximation method.")
    return int(space.n)


class TabularControl(OnlineAgent):
    """Learns a table Q[s, a]. `alpha` may be a number, "1/n", or a schedule of the visits to (s, a)."""

    def __init__(self, n_states: int, n_actions: int, *, gamma: float = 1.0,
                 alpha: float | str | Schedule = 0.1, epsilon: float | Schedule = 0.1,
                 exploration: Exploration | None = None, target_epsilon: float = 0.0, q0: float = 0.0,
                 seed: int | None = None):
        super().__init__(gamma=gamma, seed=seed)
        self.n_states, self.n_actions = n_states, n_actions
        self.Q = np.full((n_states, n_actions), float(q0))
        self.N = np.zeros((n_states, n_actions), np.int64)
        self.alpha = as_schedule(alpha)
        self.exploration, self.target_epsilon = exploration or EpsilonGreedy(epsilon), target_epsilon

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(_discrete(env.observation_space, "observation"), _discrete(env.action_space, "action"), **kwargs)

    def _encode(self, obs):
        return int(obs)

    def behavior(self, s) -> np.ndarray:
        """b(.|s), the exploring policy."""
        return self.exploration.probs(self.Q[s], self.episode)

    def _select(self, s, obs):
        b = self.behavior(s)
        a = sample(b, self.rng)
        self._prob = float(b[a])
        return a

    def target(self, s) -> np.ndarray:
        """pi(.|s), the policy being learned by off-policy methods: greedy, or `target_epsilon`-greedy."""
        return epsilon_greedy(self.Q[s], self.target_epsilon)

    def _alpha(self, s, a) -> float:
        self.N[s, a] += 1
        return self.alpha(int(self.N[s, a]))

    def act(self, obs):
        return argmax(self.Q[int(obs)], self.rng)

    @property
    def V(self) -> np.ndarray:
        return self.Q.max(1)

    def greedy(self) -> np.ndarray:
        """(S, A) matrix of the greedy policy, with ties shared."""
        return np.array([epsilon_greedy(q, 0.0) for q in self.Q])


class _Prediction(OnlineAgent):
    """Follows `behavior` (default: the target policy itself) and exposes rho = pi(A|S) / b(A|S)."""

    def __init__(self, policy: Policy, behavior: Policy | None, *, gamma, seed):
        super().__init__(gamma=gamma, seed=seed)
        self.policy, self.behavior = policy, behavior or policy
        self.rho = 1.0  # ratio of the action taken in the state being updated

    def _select(self, s, obs):
        b = self.behavior.probs(obs)
        a = sample(b, self.rng)
        self.rho = 1.0 if self.behavior is self.policy else float(self.policy.probs(obs)[a] / b[a])
        return a

    def act(self, obs):
        return sample(self.policy.probs(obs), self.rng)


class TabularPrediction(_Prediction):
    """Learns a table V[s] for a fixed policy."""

    def __init__(self, n_states: int, policy: Policy, behavior: Policy | None = None, *, gamma: float = 1.0,
                 alpha: float | str | Schedule = 0.1, v0: float = 0.0, seed: int | None = None):
        super().__init__(policy, behavior, gamma=gamma, seed=seed)
        self.V = np.full(n_states, float(v0))
        self.N = np.zeros(n_states, np.int64)
        self.alpha = as_schedule(alpha)

    @classmethod
    def for_env(cls, env, *, policy: Policy | None = None, behavior: Policy | None = None, **kwargs):
        policy = policy or UniformPolicy(_discrete(env.action_space, "action"))
        return cls(_discrete(env.observation_space, "observation"), policy, behavior, **kwargs)

    def _encode(self, obs):
        return int(obs)

    def _alpha(self, s) -> float:
        self.N[s] += 1
        return self.alpha(int(self.N[s]))

    def value(self, obs) -> float:
        return float(self.V[int(obs)])


def resolve_features(features, env) -> FeatureMap:
    """Accept a feature map, a function env -> feature map, or None for the default."""
    if features is None:
        return default_features(env)
    return features if hasattr(features, "n") else features(env)


class LinearPrediction(_Prediction):
    """v(s, w) = w'x(s) for a fixed policy."""

    def __init__(self, features: FeatureMap, policy: Policy, behavior: Policy | None = None, *,
                 gamma: float = 1.0, alpha: float = 0.01, w0=None, seed: int | None = None):
        super().__init__(policy, behavior, gamma=gamma, seed=seed)
        self.features, self.alpha = features, alpha
        self.w = np.zeros(features.n) if w0 is None else np.array(w0, float)

    @classmethod
    def for_env(cls, env, *, features=None, policy=None, behavior=None, **kwargs):
        policy = policy or UniformPolicy(_discrete(env.action_space, "action"))
        return cls(resolve_features(features, env), policy, behavior, **kwargs)

    def _encode(self, obs):
        return self.features(obs)

    def _terminal(self, obs):
        return np.zeros(self.features.n)

    def value(self, obs) -> float:
        return float(self.w @ self.features(obs))


class LinearControl(OnlineAgent):
    """q(s, a, w) = w_a'x(s): one block of weights per action, stored as the rows of W.

    For binary features `alpha` is usually set to a fraction divided by the number of active features.
    """

    def __init__(self, features: FeatureMap, n_actions: int, *, gamma: float = 1.0, alpha: float = 0.01,
                 epsilon: float | Schedule = 0.1, exploration: Exploration | None = None,
                 target_epsilon: float = 0.0, seed: int | None = None):
        super().__init__(gamma=gamma, seed=seed)
        self.features, self.n_actions, self.alpha = features, n_actions, alpha
        self.W = np.zeros((n_actions, features.n))
        self.exploration, self.target_epsilon = exploration or EpsilonGreedy(epsilon), target_epsilon

    @classmethod
    def for_env(cls, env, *, features=None, **kwargs):
        return cls(resolve_features(features, env), _discrete(env.action_space, "action"), **kwargs)

    def _encode(self, obs):
        return self.features(obs)

    def _terminal(self, obs):
        return np.zeros(self.features.n)

    def behavior(self, x) -> np.ndarray:
        return self.exploration.probs(self.W @ x, self.episode)

    def _select(self, x, obs):
        b = self.behavior(x)
        a = sample(b, self.rng)
        self._prob = float(b[a])
        return a

    def target(self, x) -> np.ndarray:
        """pi(.|s), the policy being learned by off-policy methods: greedy, or `target_epsilon`-greedy."""
        return epsilon_greedy(self.W @ x, self.target_epsilon)

    def q(self, obs) -> np.ndarray:
        return self.W @ self.features(obs)

    def act(self, obs):
        return argmax(self.q(obs), self.rng)


class Step(NamedTuple):
    s: object
    a: object
    r: float
    p: float  # b(a|s) at the time of the choice
    rho: float  # pi(a|s) / b(a|s) in prediction problems, else 1


class NStepMixin:
    """Delays each update by n steps (S&B Ch. 7).

    `_backup(window, s2, a2, done)` receives the transitions S_t, A_t, R_{t+1}, ..., of which `window[0]` is the
    one to update, and the state after the window. At the end of an episode the shorter windows are flushed.
    Place this mixin before the agent base class and set `self.n` before the first episode.
    """

    n: int

    def _begin(self):
        super()._begin()
        self._window: deque[Step] = deque()

    def _update(self, s, a, r, s2, a2, done):
        self._window.append(Step(s, a, r, self.p, getattr(self, "rho", 1.0)))
        self._last = (s2, a2, done)
        if len(self._window) == self.n:
            self._backup(self._window, s2, a2, done)
            self._window.popleft()

    def _finish(self):
        while self._window:
            self._backup(self._window, *self._last)
            self._window.popleft()
        super()._finish()

    def _backup(self, window, s2, a2, done) -> None:
        raise NotImplementedError


class EpisodicMixin:
    """Collects a whole episode and passes it to `_learn_episode(steps, s2, done)` (Monte Carlo methods).

    If the episode was truncated, `done` is False and `s2` is the state from which the return is unknown.
    """

    def _begin(self):
        super()._begin()
        self._steps: list[Step] = []

    def _update(self, s, a, r, s2, a2, done):
        self._steps.append(Step(s, a, r, self.p, getattr(self, "rho", 1.0)))
        self._last = (s2, done)

    def _finish(self):
        self._learn_episode(self._steps, *self._last)
        super()._finish()

    def _learn_episode(self, steps: list[Step], s2, done) -> None:
        raise NotImplementedError
