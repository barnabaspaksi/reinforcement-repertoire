"""Batch TD(0): the certainty-equivalence estimate from a fixed data set.

Book:         S&B §6.3 (optimality of TD(0), Examples 6.3 and 6.4).
Rule:         Sweep over all transitions, add up the TD(0) increments, apply them together, and repeat. The
              limit solves Vhat = rhat + gamma Phat Vhat for the maximum-likelihood model (Phat, rhat), which
              `solver="direct"` computes at once.
Convergence:  Deterministic for small enough alpha, to the certainty-equivalence estimate. Batch MC converges to
              the averages of returns instead: better on the training data, worse on new Markov data.
Cost:         Iterating: O(data) per sweep. Direct: O(S^2) memory and O(S^3) time.
Pitfalls:     The estimate describes the policy that generated the data; it is on-policy. States that never
              appear keep the value zero, and so do unfinished continuations into them.
Use when:     Small data sets that are expensive to collect, with a policy to be evaluated offline.
Beyond S&B:   LSTD (Bradtke & Barto, 1996; Boyan, 2002) is the same idea with linear features at O(d^2), see
              ch09. The simulation lemma (Kearns & Singh, 2002) bounds the error from errors in Phat.
"""

import numpy as np

from ...approach_utils.online import _discrete
from ...core.agent import BatchAgent
from ...core.registry import register


@register("batch_td", book="6.3", kind="batch", needs=("discrete",), tags=("td", "evaluation"))
class BatchTD(BatchAgent):
    def __init__(self, n_states, n_actions=1, *, gamma=1.0, solver="direct", alpha=None, tol=1e-10,
                 max_sweeps=100_000, seed=None):
        self.V = np.zeros(n_states)
        self.n_actions, self.gamma, self.solver = n_actions, gamma, solver
        self.alpha, self.tol, self.max_sweeps = alpha, tol, max_sweeps
        self.rng = np.random.default_rng(seed)

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(_discrete(env.observation_space, "observation"), _discrete(env.action_space, "action"), **kwargs)

    def fit(self, data):
        n = len(self.V)
        s = np.array([int(t.obs) for t in data])
        s2 = np.array([int(t.next_obs) for t in data])
        r = np.array([t.reward for t in data])
        live = np.array([not t.terminated for t in data], float)
        if self.solver == "direct":  # normal equations: visits * V = sum r + gamma * counts @ V
            visits = np.bincount(s, minlength=n).astype(float)
            counts = np.zeros((n, n))
            np.add.at(counts, (s, s2), live)
            seen = visits > 0
            A = np.diag(visits) - self.gamma * counts
            A, b = A[np.ix_(seen, seen)], np.bincount(s, weights=r, minlength=n)[seen]
            self.V[:] = 0.0
            self.V[seen] = np.linalg.solve(A, b)
            return self
        alpha = self.alpha or 1.0 / np.bincount(s).max()
        for _ in range(self.max_sweeps):
            delta = r + self.gamma * live * self.V[s2] - self.V[s]
            step = alpha * np.bincount(s, weights=delta, minlength=n)
            self.V += step
            if np.abs(step).max() < self.tol:
                break
        return self

    def value(self, obs):
        return float(self.V[int(obs)])

    def act(self, obs):
        return int(self.rng.integers(self.n_actions))
