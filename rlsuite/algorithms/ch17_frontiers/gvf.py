"""Horde: many general value functions learned in parallel, off-policy, from one stream.

Book:         S&B §17.1 (eq. 17.1), learned with GTD(lambda) of §12.11.
Rule:         A GVF is v(s) = E_pi[sum_k (prod gamma(S_i)) C_{k+1} | S_t = s], with its own target policy pi, cumulant
              C and state-dependent continuation gamma(s). Each demon i keeps weights w_i and runs GTD(lambda)
              with its own ratio, cumulant and continuation.
Convergence:  Each demon as GTD(lambda): to the minimum of its projected Bellman error for linear features.
Cost:         O(m d) per step for m demons; no interaction between them, so it is easy to parallelise.
Pitfalls:     Demons whose policy is far from the behaviour learn little, as their ratio is mostly zero. Step sizes
              have to suit cumulants of very different scale.
Use when:     Predictive knowledge or auxiliary tasks; predictions as features (predictive state).
Beyond S&B:   Sutton et al. (2011). UNREAL (Jaderberg et al., 2017) uses GVFs as auxiliary losses. For partial
              observability, GVF predictions can serve as agent state: see core/agent_state.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...approach_utils.policies import Policy
from ...core.registry import register


@dataclass(frozen=True)
class GVF:
    """cumulant(obs, a, r, obs2) -> C;  continuation(obs2) -> gamma in [0, 1]."""

    policy: Policy
    cumulant: Callable = lambda obs, a, r, obs2: r
    continuation: Callable = lambda obs2: 0.9
    name: str = ""


@register("horde_gvf", book="17.1", kind="prediction", needs=("features", "policy"),
          tags=("gvf", "lambda", "traces", "gradient", "linear", "off-policy"))
class Horde(LinearPrediction):
    """`w` has one row per demon. The default demon predicts the discounted reward of `policy`."""

    def __init__(self, features, policy, behavior=None, *, demons=None, lam=0.0, beta=0.01, **kwargs):
        super().__init__(features, policy, behavior, **kwargs)
        self.demons = demons or [GVF(policy, continuation=lambda obs, g=self.gamma: g, name="reward")]
        m = len(self.demons)
        self.lam, self.beta = lam, beta
        self.w, self.v = np.zeros((m, features.n)), np.zeros((m, features.n))

    def _begin(self):
        self.z, self._gamma = np.zeros_like(self.w), np.ones(len(self.demons))

    def start(self, obs):
        self._obs = obs
        return super().start(obs)

    def step(self, reward, obs):
        self._obs2 = obs
        action = super().step(reward, obs)
        self._obs = obs
        return action

    def end(self, reward, obs, terminated):
        self._obs2 = obs
        super().end(reward, obs, terminated)

    def _update(self, x, a, r, x2, a2, done):
        o, o2, b = self._obs, self._obs2, self.behavior.probs(self._obs)[a]
        rho = np.array([d.policy.probs(o)[a] / b for d in self.demons])
        c = np.array([d.cumulant(o, a, r, o2) for d in self.demons], float)
        g2 = np.array([0.0 if done else d.continuation(o2) for d in self.demons], float)
        delta = c + g2 * (self.w @ x2) - self.w @ x
        self.z = rho[:, None] * ((self._gamma * self.lam)[:, None] * self.z + x)
        zv = np.sum(self.z * self.v, axis=1)
        self.w += self.alpha * (delta[:, None] * self.z - (g2 * (1 - self.lam) * zv)[:, None] * x2)
        self.v += self.beta * (delta[:, None] * self.z - np.outer(self.v @ x, x))
        self._gamma = g2

    def value(self, obs):
        """Vector of predictions, one per demon."""
        return self.w @ self.features(obs)
