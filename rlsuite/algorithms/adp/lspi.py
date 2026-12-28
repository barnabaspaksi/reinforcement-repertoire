"""LSPI: least-squares policy iteration on a batch.

Book:         Extends S&B §9.8 to control. Source: Lagoudakis & Parr (2003).
Rule:         Repeat: evaluate the greedy policy pi of the current w by LSTDQ on the whole batch,
              A = sum x(s,a) [x(s,a) - gamma x(s', pi(s'))]', b = sum r x(s,a), w = A^-1 b; until w is stable.
Convergence:  Approximate policy iteration: limsup ||v_pi_k - v*|| <= 2 gamma/(1-gamma)^2 max_k ||Q_k - Q_pi_k||
              (Bertsekas & Tsitsiklis, 1996, Ch. 6). It may end in a cycle of policies within that bound.
Cost:         O(n d^2 + d^3) per iteration, with d = features times actions. Typically fewer than 10 iterations.
Pitfalls:     The batch must cover the pairs that improved policies visit. A is singular if d is large or coverage
              poor, hence `ridge`. The evaluation is off-policy, so its error can be large where data are thin.
Use when:     A fixed batch, good features, and no wish to tune step sizes.
Beyond S&B:   Bertsekas (2011) analyses policy oscillation and the exploration issue. Lazaric et al. (2012) give
              finite-sample bounds.
"""

import numpy as np

from ...approach_utils.online import _discrete, resolve_features
from ...approach_utils.policies import argmax
from ...core.agent import BatchAgent, agent_rng
from ...core.registry import register


@register("lspi", book="ext 9.8", kind="batch", needs=("features",),
          tags=("bertsekas", "least-squares", "linear", "off-policy", "control"))
class LSPI(BatchAgent):
    def __init__(self, features, n_actions, *, gamma=0.99, ridge=1e-3, tol=1e-4, max_iterations=50, seed=None):
        self.features, self.n_actions, self.gamma = features, n_actions, gamma
        self.ridge, self.tol, self.max_iterations = ridge, tol, max_iterations
        self.W = np.zeros((n_actions, features.n))
        self.rng = agent_rng(seed)
        self.iterations = 0

    @classmethod
    def for_env(cls, env, *, features=None, **kwargs):
        return cls(resolve_features(features, env), _discrete(env.action_space, "action"), **kwargs)

    def _state_action(self, X, a):
        out = np.zeros((len(X), self.n_actions, X.shape[1]))
        out[np.arange(len(X)), a] = X
        return out.reshape(len(X), -1)

    def _evaluate(self, F, F2, r):
        """Weights of the current policy: solve F'(F - gamma F2) w = F'r."""
        A = F.T @ (F - self.gamma * F2) + self.ridge * np.eye(F.shape[1])
        return np.linalg.solve(A, F.T @ r)

    def fit(self, data):
        X = np.array([self.features(t.obs) for t in data])
        X2 = np.array([self.features(t.next_obs) for t in data])
        X2[[t.terminated for t in data]] = 0.0
        r = np.array([t.reward for t in data])
        self.iterations = 0
        F = self._state_action(X, np.array([int(t.action) for t in data]))
        for _ in range(self.max_iterations):
            self.iterations += 1
            F2 = self._state_action(X2, (X2 @ self.W.T).argmax(1))
            W = self._evaluate(F, F2, r).reshape(self.W.shape)
            change, self.W = np.abs(W - self.W).max(), W
            if change < self.tol:
                break
        return self

    def q(self, obs):
        return self.W @ self.features(obs)

    def act(self, obs):
        return argmax(self.q(obs), self.rng)
