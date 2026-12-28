"""Actor-critic with eligibility traces (episodic).

Book:         S&B §13.5 (second box).
Rule:         z_w <- gamma lam_w z_w + grad v(S,w);   z_th <- gamma lam_th z_th + I grad ln pi(A|S);
              w <- w + alpha_w delta z_w;  theta <- theta + alpha_theta delta z_th;  I <- gamma I.
Convergence:  As one-step actor-critic. lam_th = 1 approaches REINFORCE with baseline (less bias, more variance),
              lam_th = 0 is the one-step method.
Cost:         O(d) per step, four vectors.
Pitfalls:     Two step sizes and two trace parameters. Long traces require smaller steps.
Use when:     Default among the linear policy-gradient methods for delayed rewards.
Beyond S&B:   The actor trace estimates the same quantity as GAE (Schulman et al., 2016) in the backward view.
              Kimura & Kobayashi (1998) introduced traces in the actor.
"""

import numpy as np

from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("actor_critic_traces", book="13.5", kind="control", needs=("features",),
          tags=("policy-gradient", "actor-critic", "traces", "lambda", "linear", "on-policy", "continuous-actions"))
class ActorCriticTraces(PolicyGradientAgent):
    def __init__(self, *args, lam_theta=0.8, lam_w=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam_theta, self.lam_w = lam_theta, lam_w

    def _begin(self):
        self._I = 1.0
        self.z_w, self.z_theta = np.zeros_like(self.w), np.zeros_like(self.pi.theta)

    def _update(self, s, a, r, s2, a2, done):
        (x, xc), (_, xc2) = s, s2
        delta = r + self.gamma * self.w @ xc2 - self.w @ xc
        self.z_w = self.gamma * self.lam_w * self.z_w + xc
        self.z_theta = self.gamma * self.lam_theta * self.z_theta + self._I * self.pi.grad_log(x, a)
        self.w += self.alpha_w * delta * self.z_w
        self.pi.theta += self.alpha_theta * delta * self.z_theta
        self._I *= self.gamma
