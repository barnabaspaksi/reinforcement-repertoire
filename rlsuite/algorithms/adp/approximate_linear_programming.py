"""Approximate linear programming: the exact LP restricted to v = X w.

Book:         Extends S&B §9.4. Source: Schweitzer & Seidmann (1985); de Farias & Van Roy (2003).
Rule:         min_w c'Xw  s.t.  Xw >= T Xw.  Then act greedily with respect to Xw.
Convergence:  If the constant function is in the span: ||v* - Xw||_{1,c} <= 2/(1-gamma) min_w ||v* - Xw||_inf. No
              iteration, no divergence, one optimisation.
Cost:         d variables but still S A constraints; constraint sampling (de Farias & Van Roy, 2004) reduces them.
Pitfalls:     Infeasible without a constant feature, so one is added by default. Unlike in the exact LP the weights c
              matter: they should resemble the occupancy of good policies. Xw is an upper bound on v*.
Use when:     Model known, good low-dimensional features, and a wish for guarantees.
Beyond S&B:   A smoothed version relaxes the constraints and improves the bounds (Desai et al., 2012).
"""

import numpy as np
from scipy.optimize import linprog

from ...approach_utils.features import feature_matrix
from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy, mdp_from_env
from ...core.registry import register


@register("approximate_linear_programming", book="ext 9.4", kind="solver", needs=("model", "features"),
          tags=("approximate", "bertsekas", "lp", "linear"))
class ApproximateLP(Planner):
    def __init__(self, mdp, features, *, weights=None, add_constant=True, seed=None):
        super().__init__(mdp, seed=seed)
        X = feature_matrix(features, mdp.n_states)
        if add_constant:
            X = np.column_stack([X, np.ones(mdp.n_states)])
        X[mdp.terminal] = 0.0
        self.X = X
        self.c = np.where(mdp.terminal, 0.0, 1.0) if weights is None else np.asarray(weights, float)

    @classmethod
    def for_env(cls, env, *, features=None, gamma=None, **kwargs):
        from ...approach_utils.online import resolve_features

        return cls(mdp_from_env(env, gamma), resolve_features(features, env), **kwargs)

    def _solve(self):
        mdp, X = self.mdp, self.X
        live = ~mdp.terminal
        A = X[live][:, None, :] - mdp.gamma * mdp.P_cont[live] @ X
        res = linprog(self.c @ X, A_ub=-A.reshape(-1, X.shape[1]), b_ub=-mdp.r[live].reshape(-1),
                      bounds=(None, None), method="highs")
        if not res.success:
            raise RuntimeError(f"approximate LP failed: {res.message}")
        v = X @ res.x
        q = mdp.q_from_v(v)
        return Solution(v, q, greedy_policy(q), int(res.nit), info={"w": res.x})
