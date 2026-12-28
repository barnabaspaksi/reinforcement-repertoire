"""Differential semi-gradient n-step Sarsa.

Book:         S&B §10.5 (eqs. 10.14 and 10.15, box).
Rule:         delta = sum_{i=1}^{n} (R_{t+i} - Rbar) + q(S_{t+n},A_{t+n}) - q(S_t,A_t);
              Rbar += beta delta;  w += alpha delta grad q(S_t,A_t).
Convergence:  As differential Sarsa.
Cost:         O(n d) memory, O(d) per step.
Pitfalls:     The error of Rbar enters the target n times, so a poor early estimate hurts more for large n; use a
              smaller beta. S&B discuss the choice of the error that drives Rbar in Exercise 10.8.
Use when:     Continuing tasks with delayed consequences.
Beyond S&B:   Average-reward policy gradients use the same differential returns (§13.6).
"""

from ...approach_utils.online import LinearControl, NStepMixin
from ...core.registry import register


@register("nstep_differential_sarsa", book="10.5", kind="control", needs=("features",),
          tags=("n-step", "linear", "on-policy", "average-reward"))
class NStepDifferentialSarsa(NStepMixin, LinearControl):
    next_action_first = True

    def __init__(self, *args, n=4, beta=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.n, self.beta, self.r_bar = n, beta, 0.0

    def _backup(self, window, x2, a2, done):
        x, a = window[0].s, window[0].a
        delta = sum(k.r - self.r_bar for k in window) + self.W[a2] @ x2 - self.W[a] @ x
        self.r_bar += self.beta * delta
        self.W[a] += self.alpha * delta * x
