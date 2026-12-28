"""Iterative policy evaluation.

Book:         S&B §4.1 (eq. 4.5 and box).
Rule:         v(s) <- sum_a pi(a|s) sum_{s',r} p(s',r|s,a)[r + gamma v(s')], swept over all states.
              `in_place=True` uses new values at once (Gauss-Seidel); False uses two arrays (Jacobi).
Convergence:  T_pi is a gamma-contraction in the sup norm, so ||v_k - v_pi|| <= gamma^k ||v_0 - v_pi||. With
              gamma = 1 it converges iff pi is proper, i.e. reaches termination with probability one
              (Bertsekas & Tsitsiklis, 1996, Ch. 2), then as a contraction in a weighted sup norm.
Cost:         O(S^2 A) once to form P_pi, then O(S^2) per sweep. A direct solve costs O(S^3).
Pitfalls:     A small change between sweeps is not a small error: the error is at most
              gamma/(1-gamma) times the last change, which is huge for gamma near 1.
Use when:     The model is known and S fits in memory; as the inner step of policy iteration.
Beyond S&B:   Bertsekas (2019), Ch. 4, for error bounds that stop much earlier. TD methods are stochastic
              approximations of this same fixed-point iteration.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.registry import register


@register("policy_evaluation", book="4.1", kind="solver", needs=("model", "policy"), tags=("evaluation",))
class PolicyEvaluation(Planner):
    """`policy` is an (S, A) matrix, or an object with `probs(s)`; the default is uniformly random."""

    def __init__(self, mdp, *, policy=None, tol=1e-10, max_sweeps=100_000, in_place=True, seed=None):
        super().__init__(mdp, seed=seed)
        if policy is None:
            policy = np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)
        elif hasattr(policy, "probs"):
            policy = np.array([policy.probs(s) for s in range(mdp.n_states)])
        self.policy, self.tol, self.max_sweeps, self.in_place = policy, tol, max_sweeps, in_place

    def _solve(self):
        P, r = self.mdp.under_policy(self.policy)
        gamma, v, residuals = self.mdp.gamma, np.zeros(self.mdp.n_states), []
        for _ in range(self.max_sweeps):
            old = v.copy()
            if self.in_place:
                for s in np.flatnonzero(~self.mdp.terminal):
                    v[s] = r[s] + gamma * P[s] @ v
            else:
                v = r + gamma * P @ v
            residuals.append(float(np.abs(v - old).max()))
            if residuals[-1] < self.tol:
                break
        return Solution(v, self.mdp.q_from_v(v), self.policy, len(residuals), residuals)
