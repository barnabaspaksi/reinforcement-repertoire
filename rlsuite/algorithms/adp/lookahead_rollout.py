"""Approximation in value space: multistep lookahead, truncated rollout and terminal value.

Book:         S&B §8.9 to §8.11 treat the parts. Source: Bertsekas (2019), Ch. 2 and 5; Bertsekas (2020, 2022).
Rule:         Given an approximation J and a base policy mu, act greedily with respect to T^{l-1} T_mu^m J: l-step
              lookahead, m steps of rollout with mu, then J at the leaves.
Convergence:  With ||J - v*|| <= eps the policy loses at most 2 gamma^l eps/(1-gamma). Much sharper locally: the
              one-step lookahead policy's value is the result of a Newton step for v = Tv from T^{l-1} T_mu^m J, so
              the error is squared, not just multiplied by gamma. If J = v_mu, performance is never worse than mu's.
Cost:         Here exact, O((l + m) S^2 A) for all states at once. Online implementations work from the current state
              only and sample the rollout (ch08_planning/rollout.py, mcts.py).
Pitfalls:     Truncated rollout without a sensible J ignores the future beyond the horizon. The lookahead policy can
              be unstable (improper) if J is poor; more lookahead enlarges the region where it is stable.
Use when:     An offline value function or heuristic exists and the online computation can afford a model.
Beyond S&B:   This is the scheme behind TD-Gammon, AlphaZero and model predictive control, where J is the terminal
              cost and l the horizon (Bertsekas, 2022).
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("lookahead_rollout", book="ext 8.10", kind="solver", needs=("model",),
          tags=("approximate", "bertsekas", "planning", "newton"))
class LookaheadRollout(Planner):
    """`J` defaults to zero and `base` (an (S, A) matrix) to the greedy policy for J."""

    def __init__(self, mdp, *, J=None, base=None, lookahead=1, rollout_steps=0, seed=None):
        super().__init__(mdp, seed=seed)
        if lookahead < 1:
            raise ValueError("lookahead must be at least 1")
        self.J = np.zeros(mdp.n_states) if J is None else np.where(mdp.terminal, 0.0, J)
        self.base, self.lookahead, self.rollout_steps = base, lookahead, rollout_steps

    def _solve(self):
        mdp, v = self.mdp, self.J
        base = greedy_policy(mdp.q_from_v(v)) if self.base is None else np.asarray(self.base, float)
        P, r = mdp.under_policy(base)
        for _ in range(self.rollout_steps):
            v = r + mdp.gamma * P @ v
        for _ in range(self.lookahead - 1):
            v = mdp.q_from_v(v).max(1)
        q = mdp.q_from_v(v)
        return Solution(q.max(1), q, greedy_policy(q), self.lookahead + self.rollout_steps)
