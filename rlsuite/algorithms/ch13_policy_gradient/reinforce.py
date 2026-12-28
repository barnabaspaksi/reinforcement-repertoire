"""REINFORCE: Monte Carlo policy gradient.

Book:         S&B §13.3 (eq. 13.8, box); continuous actions, §13.7.
Rule:         theta <- theta + alpha gamma^t G_t grad ln pi(A_t|S_t, theta), after each episode.
Convergence:  Unbiased estimate of grad v(s_0) by the policy gradient theorem (§13.2), so it converges to a
              stationary point for decreasing alpha. With exact gradients, tabular softmax even reaches the
              global optimum, but possibly exponentially slowly (Agarwal et al., 2021; Li et al., 2021).
Cost:         O(d) per step plus storage of the episode.
Pitfalls:     Very high variance, which grows with the horizon. Dropping gamma^t (`discount_correction=False`), as
              is common, yields the gradient of no objective (Nota & Thomas, 2020). A truncated episode has an
              incomplete return, which biases the gradient.
Use when:     Short episodes, stochastic optimal policies, or as an unbiased reference.
Beyond S&B:   Williams (1992). Kakade (2002) and trust-region methods fix the dependence on the parametrisation:
              natural_actor_critic.py and deep/trpo.py.
"""

from ...approach_utils.online import EpisodicMixin
from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("reinforce", book="13.3", kind="control", needs=("features",),
          tags=("policy-gradient", "monte-carlo", "linear", "on-policy", "continuous-actions"))
class REINFORCE(EpisodicMixin, PolicyGradientAgent):
    def __init__(self, *args, discount_correction=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.discount_correction = discount_correction

    def _learn_episode(self, steps, s2, done):
        G, returns = 0.0, []
        for k in reversed(steps):
            G = k.r + self.gamma * G
            returns.append(G)
        for t, (k, G) in enumerate(zip(steps, reversed(returns))):
            scale = self.gamma**t if self.discount_correction else 1.0
            self.pi.theta += self.alpha_theta * scale * G * self.pi.grad_log(k.s[0], k.a)
