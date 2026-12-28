"""Differential semi-gradient Sarsa for the average-reward setting.

Book:         S&B §10.3 (eqs. 10.6 to 10.12, box); §10.4 argues against discounting with approximation.
Rule:         delta = R - Rbar + q(S',A',w) - q(S,A,w);  Rbar += beta delta;  w += alpha delta grad q(S,A,w).
Convergence:  For a fixed policy, average-reward TD converges on-policy with linear features if the constant
              function is not representable (Tsitsiklis & Van Roy, 1999). For control the caveats of Sarsa apply.
Cost:         O(d) per step.
Pitfalls:     Needs an ergodic (at least unichain) problem, so that the reward rate does not depend on the start.
              Differential values are fixed only up to a constant and may drift together. beta is a second step
              size and should be smaller than alpha.
Use when:     Truly continuing tasks: queues, control loops, maintenance, servers.
Beyond S&B:   Mahadevan (1996) surveys average-reward RL. For off-policy learning see
              differential_q_learning.py and rvi_q_learning.py; Bertsekas, DPOC Vol. II, Ch. 5, has the theory.
"""

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("differential_sarsa", book="10.3", kind="control", needs=("features",),
          tags=("td", "linear", "on-policy", "average-reward"))
class DifferentialSarsa(LinearControl):
    """`gamma` has no role here and is ignored. If the task has episodes, their ends are treated as state x = 0."""

    next_action_first = True

    def __init__(self, *args, beta=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.r_bar = beta, 0.0

    def _update(self, x, a, r, x2, a2, done):
        delta = r - self.r_bar + self.W[a2] @ x2 - self.W[a] @ x
        self.r_bar += self.beta * delta
        self.W[a] += self.alpha * delta * x
