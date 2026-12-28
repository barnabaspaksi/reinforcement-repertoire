"""Linear programming solution of an MDP.

Book:         S&B §4.7 mentions LP as an alternative to DP. Source: Manne (1960); d'Epenoux (1963).
Rule:         primal: min c'v  s.t.  v(s) >= r(s,a) + gamma sum_s' p(s'|s,a) v(s') for all (s, a).
              dual: the multipliers are discounted occupancies d(s,a), and pi(a|s) is proportional to d(s,a).
Convergence:  Exact: v* is the smallest function with v >= Tv, for any positive weights c. The simplex method with
              block pivots is policy iteration (Puterman, 1994, §6.9).
Cost:         S variables and S A constraints. S&B: practical for problems about 100 times smaller than DP.
Pitfalls:     Degenerate problems and gamma near 1 are numerically delicate. With gamma = 1 the primal is bounded only
              if a proper policy exists.
Use when:     Extra constraints on occupancies (constrained MDPs, Altman, 1999), or for duality arguments.
Beyond S&B:   The dual view underlies approximate LP (approximate_linear_programming.py), REPS (Peters et al.,
              2010) and imitation learning by occupancy matching.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from ...core.agent import Planner, Solution
from ...core.registry import register


@register("linear_programming", book="ext 4.7", kind="solver", needs=("model",), tags=("exact", "bertsekas", "lp"))
class LinearProgramming(Planner):
    def _solve(self):
        mdp, nS, nA = self.mdp, self.mdp.n_states, self.mdp.n_actions
        live = np.flatnonzero(~mdp.terminal)
        rows = np.repeat(np.eye(nS)[live], nA, axis=0) - mdp.gamma * mdp.P_cont[live].reshape(-1, nS)
        rows, rhs = rows[:, live], mdp.r[live].reshape(-1)
        res = linprog(np.ones(len(live)), A_ub=csr_matrix(-rows), b_ub=-rhs, bounds=(None, None), method="highs")
        if not res.success:
            raise RuntimeError(f"linear program failed: {res.message}")
        v = np.zeros(nS)
        v[live] = res.x
        d = np.zeros((nS, nA))
        d[live] = -res.ineqlin.marginals.reshape(-1, nA)
        d[mdp.terminal, 0] = 1.0
        policy = d / d.sum(1, keepdims=True)
        return Solution(v, mdp.q_from_v(v), policy, int(res.nit), info={"occupancy": d})
