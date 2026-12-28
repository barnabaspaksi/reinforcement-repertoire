"""REINFORCE with a learned state-value baseline.

Book:         S&B §13.4 (eq. 13.11, box).
Rule:         delta = G_t - v(S_t, w);  w <- w + alpha_w delta grad v;
              theta <- theta + alpha_theta gamma^t delta grad ln pi(A_t|S_t).
Convergence:  The baseline does not depend on the action, so the gradient stays unbiased, whatever the quality of
              v. Convergence as for REINFORCE.
Cost:         O(d) per step for the actor and the critic each.
Pitfalls:     The state value is a good, not the variance-optimal baseline (Greensmith et al., 2004). This is
              not actor-critic: v is not used for bootstrapping, so there is no bias but also no online learning.
              Truncated returns are completed with v(S_T), which does add bias.
Use when:     Always instead of plain REINFORCE.
Beyond S&B:   alpha_w can be set as for any linear method (eq. 9.19); alpha_theta depends on the reward scale and
              is harder to choose, which motivates normalised (natural) gradients.
"""

from ...approach_utils.online import EpisodicMixin
from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("reinforce_baseline", book="13.4", kind="control", needs=("features",),
          tags=("policy-gradient", "monte-carlo", "linear", "on-policy", "continuous-actions"))
class REINFORCEBaseline(EpisodicMixin, PolicyGradientAgent):
    def _learn_episode(self, steps, s2, done):
        G, returns = self.w @ s2[1], []
        for k in reversed(steps):
            G = k.r + self.gamma * G
            returns.append(G)
        for t, (k, G) in enumerate(zip(steps, reversed(returns))):
            x, xc = k.s
            delta = G - self.w @ xc
            self.w += self.alpha_w * delta * xc
            self.pi.theta += self.alpha_theta * self.gamma**t * delta * self.pi.grad_log(x, k.a)
