"""LinUCB: contextual bandit with a linear reward model per arm.

Book:         S&B §2.9 (associative search) motivates the setting; the method is Li et al. (2010).
Rule:         For each arm, ridge regression A_a = lam I + sum x x', b_a = sum r x, theta_a = A_a^-1 b_a, and
              A_t = argmax_a theta_a'x + c sqrt(x' A_a^-1 x).
Convergence:  If E[r | x, a] is linear in x, the regret is of order d sqrt(T) up to log factors, given a
              suitable c (Abbasi-Yadkori et al., 2011, for the closely related OFUL algorithm).
Cost:         O(k d^2) per play with Sherman-Morrison updates of the inverse, and O(k d^2) memory.
Pitfalls:     Under misspecification the regret can be linear in T. The bonus treats contexts as given: if
              actions influence later contexts, the problem is an MDP and this method is myopic.
Use when:     Actions affect only the immediate reward and informative features exist, as in
              recommendation, treatment assignment or algorithm selection.
Beyond S&B:   Linear Thompson sampling (Agrawal & Goyal, 2013) randomises instead of adding a bonus. In MDPs
              the analogue is LSVI-UCB (Jin et al., 2020).
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.online import _discrete, resolve_features
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("linucb", book="ext 2.9", kind="bandit", needs=("features",), tags=("contextual", "optimism"))
class LinUCB(BanditAgent):
    def __init__(self, features, k, *, c=1.0, ridge=1.0, seed=None):
        super().__init__(k, seed=seed)
        self.features, self.c = features, c
        self.A_inv = np.stack([np.eye(features.n) / ridge] * k)
        self.b = np.zeros((k, features.n))
        self.theta = np.zeros((k, features.n))

    @classmethod
    def for_env(cls, env, *, features=None, **kwargs):
        return cls(resolve_features(features, env), _discrete(env.action_space, "action"), **kwargs)

    def _choose(self, obs):
        x = self.features(obs)
        width = np.sqrt(np.einsum("i,kij,j->k", x, self.A_inv, x))
        return argmax(self.theta @ x + self.c * width, self.rng)

    def _learn(self, obs, a, r):
        x = self.features(obs)
        Ax = self.A_inv[a] @ x
        self.A_inv[a] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[a] += r * x
        self.theta[a] = self.A_inv[a] @ self.b[a]

    def act(self, obs):
        return argmax(self.theta @ self.features(obs), self.rng)
