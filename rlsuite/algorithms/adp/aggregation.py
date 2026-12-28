"""State aggregation: solve a smaller aggregate MDP.

Book:         S&B §9.3 uses aggregation as a feature map. Source here: Bertsekas (2019), Ch. 6; Bertsekas &
              Tsitsiklis (1996), Ch. 6.
Rule:         Phi[s, g] = membership of state s in group g, D[g, s] = weight of s within g. Iterate
              r <- D max_a [r(s,a) + gamma P_a (Phi r)], then act by one-step lookahead on v = Phi r.
Convergence:  D T Phi is a sup-norm contraction, because D and Phi are row-stochastic: always convergent, for any
              grouping. For hard aggregation |v - v*| <= eps/(1-gamma), with eps the largest variation of v* within
              a group.
Cost:         O(S^2 A) per sweep here; O(S b) with sampling or sparse storage.
Pitfalls:     Piecewise constant values: greedy decisions near group borders are poor, though the final lookahead
              with the true model repairs much of it. With gamma = 1 the bound is void.
Use when:     Similar states are known, e.g. by discretisation or from the values of a heuristic.
Beyond S&B:   Bertsekas (2018) groups states by features or by a heuristic's value (biased aggregation).
              Bisimulation metrics (Ferns et al., 2004) give a theory of which states may be merged.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("aggregation", book="ext 9.3", kind="solver", needs=("model",), tags=("approximate", "bertsekas"))
class Aggregation(Planner):
    """`groups` is an integer array (hard aggregation) or a row-stochastic (S, G) matrix (soft aggregation)."""

    def __init__(self, mdp, groups=None, *, disaggregation=None, tol=1e-10, max_sweeps=100_000, seed=None):
        super().__init__(mdp, seed=seed)
        groups = np.arange(mdp.n_states) if groups is None else np.asarray(groups)
        self.Phi = np.eye(int(groups.max()) + 1)[groups] if groups.ndim == 1 else groups.astype(float)
        member = self.Phi * ~mdp.terminal[:, None]
        if disaggregation is None:
            total = member.sum(0)
            disaggregation = np.divide(member, total, out=np.zeros_like(member), where=total > 0).T
        self.D, self.tol, self.max_sweeps = np.asarray(disaggregation, float), tol, max_sweeps

    def _solve(self):
        r, residuals = np.zeros(self.Phi.shape[1]), []
        for _ in range(self.max_sweeps):
            new = self.D @ self.mdp.q_from_v(self.Phi @ r).max(1)
            residuals.append(float(np.abs(new - r).max()))
            r = new
            if residuals[-1] < self.tol:
                break
        v = np.where(self.mdp.terminal, 0.0, self.Phi @ r)
        q = self.mdp.q_from_v(v)
        return Solution(v, q, greedy_policy(q), len(residuals), residuals, {"r": r})
