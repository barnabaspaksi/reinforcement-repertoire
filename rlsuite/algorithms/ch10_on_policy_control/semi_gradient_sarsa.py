"""Episodic semi-gradient Sarsa with linear function approximation.

Book:         S&B §10.1 (eqs. 10.1 and 10.2, box; mountain car, Example 10.1).
Rule:         w <- w + alpha [R + gamma q(S',A',w) - q(S,A,w)] grad q(S,A,w).
Convergence:  For a fixed policy as linear TD(0). For control with epsilon-greedy improvement there is no
              convergence in general: the weights stay in a bounded region and may chatter (Gordon, 2000). With
              policies that are Lipschitz in q with a small constant it converges (Perkins & Precup, 2003).
Cost:         O(d) per action and step.
Pitfalls:     Optimistic starts explore only as far as features generalise. With a coarse representation the best
              greedy policy may be no fixed point. alpha should be a fraction of 1/(active features).
Use when:     Continuous states of low dimension and few actions, with tile coding or a Fourier basis: fast,
              and usually needs no tuning beyond alpha.
Beyond S&B:   Bertsekas (2019), Ch. 5, and Bertsekas & Tsitsiklis (1996), Ch. 6, analyse chattering of optimistic
              policy iteration through the geometry of greedy regions.
"""

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("semi_gradient_sarsa", book="10.1", kind="control", needs=("features",),
          tags=("td", "linear", "on-policy"))
class SemiGradientSarsa(LinearControl):
    next_action_first = True

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.W[a2] @ x2 - self.W[a] @ x
        self.W[a] += self.alpha * delta * x
