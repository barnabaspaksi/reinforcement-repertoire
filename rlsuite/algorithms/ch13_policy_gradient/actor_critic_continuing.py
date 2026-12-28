"""Actor-critic with eligibility traces for continuing problems (average reward).

Book:         S&B §13.6 (eqs. 13.15 to 13.18, box).
Rule:         delta = R - Rbar + v(S',w) - v(S,w);  Rbar += alpha_r delta;
              z_w <- lam_w z_w + grad v;  z_th <- lam_th z_th + grad ln pi;  both weights follow delta z.
Convergence:  To a neighbourhood of a stationary point of the reward rate, for ergodic problems with a faster
              critic (Bhatnagar et al., 2009).
Cost:         O(d) per step.
Pitfalls:     No discounting, so traces decay by lam only and lam = 1 never forgets. A reward rate estimated too
              slowly biases every update. Needs ergodicity under all policies met.
Use when:     Continuing control with stochastic or continuous actions.
Beyond S&B:   Here the policy gradient theorem needs no factor gamma^t, and the state weighting is exactly the
              on-policy distribution: the average-reward form is the cleaner theory (Marbach & Tsitsiklis, 2001).
"""

import numpy as np

from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("actor_critic_continuing", book="13.6", kind="control", needs=("features",),
          tags=("policy-gradient", "actor-critic", "traces", "average-reward", "linear", "on-policy",
                "continuous-actions"))
class ActorCriticContinuing(PolicyGradientAgent):
    """`gamma` has no role here and is ignored."""

    def __init__(self, *args, lam_theta=0.5, lam_w=0.5, alpha_r=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam_theta, self.lam_w, self.alpha_r, self.r_bar = lam_theta, lam_w, alpha_r, 0.0

    def _begin(self):
        self.z_w, self.z_theta = np.zeros_like(self.w), np.zeros_like(self.pi.theta)

    def _update(self, s, a, r, s2, a2, done):
        (x, xc), (_, xc2) = s, s2
        delta = r - self.r_bar + self.w @ xc2 - self.w @ xc
        self.r_bar += self.alpha_r * delta
        self.z_w = self.lam_w * self.z_w + xc
        self.z_theta = self.lam_theta * self.z_theta + self.pi.grad_log(x, a)
        self.w += self.alpha_w * delta * self.z_w
        self.pi.theta += self.alpha_theta * delta * self.z_theta
