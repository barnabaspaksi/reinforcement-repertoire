"""Bandit problems: the 10-armed testbed (S&B §2.3), its drifting form (Exercise 2.5), and contextual arms."""

import gymnasium as gym
import numpy as np

from ..approach_utils.features import Identity
from .spec import register_task


class BanditEnv(gym.Env):
    """Each reset draws a new problem. `drift` > 0 adds random-walk increments to the means after every play."""

    def __init__(self, k=10, kind="gaussian", mean=0.0, spread=1.0, drift=0.0, arms=None):
        self.k, self.kind, self.mean, self.spread, self.drift, self.arms = k, kind, mean, spread, drift, arms
        self.observation_space, self.action_space = gym.spaces.Discrete(1), gym.spaces.Discrete(k)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.arms is not None:
            self.q = np.array(self.arms, float)
        elif self.kind == "bernoulli":
            self.q = self.np_random.random(self.k)
        elif self.drift:
            self.q = np.full(self.k, float(self.mean))
        else:
            self.q = self.np_random.normal(self.mean, self.spread, self.k)
        return 0, {}

    def step(self, a):
        q = self.q[a]
        r = float(self.np_random.random() < q) if self.kind == "bernoulli" else float(self.np_random.normal(q))
        info = {"optimal": bool(q == self.q.max()), "regret": float(self.q.max() - q)}
        if self.drift:
            self.q = self.q + self.np_random.normal(0.0, self.drift, self.k)
        return 0, r, False, False, info


class LinearContextualBandit(gym.Env):
    """Contexts are standard normal vectors; the mean reward of arm a is theta_a'x."""

    def __init__(self, k=5, dim=4, noise=0.5):
        self.k, self.dim, self.noise = k, dim, noise
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)
        self.action_space = gym.spaces.Discrete(k)

    def _context(self):
        self.x = self.np_random.normal(size=self.dim)
        return self.x

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.theta = self.np_random.normal(size=(self.k, self.dim)) / np.sqrt(self.dim)
        return self._context(), {}

    def step(self, a):
        means = self.theta @ self.x
        r = float(self.np_random.normal(means[a], self.noise))
        return self._context(), r, False, False, {"regret": float(means.max() - means[a])}


@register_task("bandit_testbed", book="§2.3", continuing=True)
def bandit_testbed(k=10, mean=0.0):
    """10-armed Gaussian testbed; q*(a) ~ N(mean, 1), rewards N(q*(a), 1)."""
    return BanditEnv(k, mean=mean)


@register_task("bandit_drifting", book="Exercise 2.5", continuing=True)
def bandit_drifting(k=10, drift=0.01):
    """Arms start equal and perform independent random walks."""
    return BanditEnv(k, drift=drift)


@register_task("bandit_bernoulli", book="Lattimore & Szepesvari (2020)", continuing=True)
def bandit_bernoulli(k=10, arms=None):
    """Bernoulli arms with uniformly drawn, or given, success probabilities."""
    return BanditEnv(len(arms) if arms is not None else k, "bernoulli", arms=arms)


@register_task("bandit_contextual", book="§2.9", continuing=True, features=lambda env: Identity(env.unwrapped.dim))
def bandit_contextual(k=5, dim=4, noise=0.5):
    """Linear contextual bandit (associative search)."""
    return LinearContextualBandit(k, dim, noise)
