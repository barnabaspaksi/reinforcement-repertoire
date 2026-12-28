"""Episodic n-step semi-gradient Sarsa.

Book:         S&B §10.2 (eqs. 10.4 and 10.5, box).
Rule:         w <- w + alpha [G_{t:t+n} - q(S_t,A_t,w)] grad q(S_t,A_t,w), bootstrapping from q(S_{t+n},A_{t+n}).
Convergence:  As one-step semi-gradient Sarsa; the bias of the fixed point shrinks with n.
Cost:         O(n d) memory, O(d) per step.
Pitfalls:     Larger n needs smaller alpha. S&B find intermediate n (about 4) best on mountain car.
Use when:     Delayed rewards with linear features; compare Sarsa(lambda) in ch12, which is often better still.
Beyond S&B:   The same targets with a neural network and parallel actors give A3C (Mnih et al., 2016).
"""

from ...approach_utils.online import LinearControl, NStepMixin
from ...core.registry import register


@register("nstep_semi_gradient_sarsa", book="10.2", kind="control", needs=("features",),
          tags=("n-step", "linear", "on-policy"))
class NStepSemiGradientSarsa(NStepMixin, LinearControl):
    next_action_first = True

    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, x2, a2, done):
        G = self.W[a2] @ x2
        for k in reversed(window):
            G = k.r + self.gamma * G
        x, a = window[0].s, window[0].a
        self.W[a] += self.alpha * (G - self.W[a] @ x) * x
