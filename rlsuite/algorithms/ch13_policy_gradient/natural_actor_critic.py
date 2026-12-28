"""Incremental natural actor-critic with compatible features.

Book:         Extends S&B §13.5; natural gradients are mentioned in the notes to Ch. 13.
Rule:         With psi = grad ln pi(A|S):  critic w as in TD(0);  u <- u + alpha_u [delta - u'psi] psi;
              theta <- theta + alpha_theta u.
              u is the regression of the advantage on the compatible features, and equals F^-1 grad J.
Convergence:  To a neighbourhood of a stationary point (Bhatnagar et al., 2009). With exact quantities the tabular
              softmax case converges globally at O(1/t) without dependence on the state distribution, since
              the update is soft policy iteration (Agarwal et al., 2021).
Cost:         O(d) per step; no Fisher matrix is formed or inverted.
Pitfalls:     Three step sizes, with the critic and u faster than theta. With function approximation the quality
              depends on how well the compatible features explain the advantage.
Use when:     Plain policy gradients stall on plateaus or depend strongly on the parametrisation.
Beyond S&B:   Amari (1998); Kakade (2002); Peters & Schaal (2008). TRPO and PPO (deep/) approximate the same step
              for networks.
"""

import numpy as np

from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("natural_actor_critic", book="ext 13.5", kind="control", needs=("features",),
          tags=("policy-gradient", "natural-gradient", "actor-critic", "linear", "on-policy", "continuous-actions"))
class NaturalActorCritic(PolicyGradientAgent):
    def __init__(self, *args, alpha_u=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_u, self.u = alpha_u, np.zeros_like(self.pi.theta)

    def _update(self, s, a, r, s2, a2, done):
        (x, xc), (_, xc2) = s, s2
        delta = r + self.gamma * self.w @ xc2 - self.w @ xc
        self.w += self.alpha_w * delta * xc
        psi = self.pi.grad_log(x, a)
        self.u += self.alpha_u * (delta - np.sum(self.u * psi)) * psi
        self.pi.theta += self.alpha_theta * self.u
