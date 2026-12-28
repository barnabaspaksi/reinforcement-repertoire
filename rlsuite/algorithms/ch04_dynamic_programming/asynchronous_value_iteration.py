"""Asynchronous value iteration: in-place backups in any order.

Book:         S&B §4.5; the prioritized order is the planning core of §8.4.
Rule:         Pick one state, back it up in place, repeat. `order` is "gauss_seidel" (index sweeps),
              "symmetric" (alternating sweeps), "random", or "prioritized" (largest Bellman residual first).
Convergence:  To v* if every state is backed up infinitely often, even with outdated values from other
              processors (Bertsekas, 1982; Bertsekas & Tsitsiklis, 1989, Ch. 6). This holds because T is a
              sup-norm contraction: the error box shrinks whatever the order. In 2-norm it would fail.
Cost:         O(S A) per backup here. Gauss-Seidel is at least as fast as synchronous sweeps for the same
              work. Prioritizing costs extra to maintain residuals: O(S^2 A) per backup in this dense
              version, so it is counted in backups, not seconds.
Pitfalls:     The best order depends on the problem: sweeping against the flow of information wastes work.
              Prioritized orders can starve states with small residuals. `iterations` counts single backups.
Use when:     Large S with local structure, parallel hardware, or when only part of the space matters (then
              see ch08_planning/rtdp.py).
Beyond S&B:   This is the convergence argument behind Q-learning (Tsitsiklis, 1994), where updates are both
              asynchronous and noisy.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register

ORDERS = ("gauss_seidel", "symmetric", "random", "prioritized")


@register("asynchronous_value_iteration", book="4.5", kind="solver", needs=("model",),
          tags=("exact", "asynchronous"))
class AsynchronousValueIteration(Planner):
    def __init__(self, mdp, *, order="gauss_seidel", tol=1e-10, max_sweeps=100_000, seed=None):
        super().__init__(mdp, seed=seed)
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        self.order, self.tol, self.max_sweeps = order, tol, max_sweeps

    def _solve(self):
        mdp, v = self.mdp, np.zeros(self.mdp.n_states)
        live, residuals, backups = np.flatnonzero(~mdp.terminal), [], 0
        for sweep in range(self.max_sweeps):
            for i in range(len(live)):
                if self.order == "gauss_seidel":
                    s = live[i]
                elif self.order == "symmetric":
                    s = live[i if sweep % 2 == 0 else -1 - i]
                elif self.order == "random":
                    s = self.rng.choice(live)
                else:
                    s = np.argmax(np.abs(mdp.q_from_v(v).max(1) - v))
                v[s] = mdp.q_state(s, v).max()
                backups += 1
            residuals.append(float(np.abs(mdp.q_from_v(v).max(1) - v).max()))
            if residuals[-1] < self.tol:
                break
        q = mdp.q_from_v(v)
        return Solution(v, q, greedy_policy(q), backups, residuals)
