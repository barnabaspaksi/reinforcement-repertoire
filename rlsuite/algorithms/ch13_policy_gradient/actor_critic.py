"""One-step actor-critic (episodic).

Book:         S&B §13.5 (eqs. 13.12 to 13.14, box).
Rule:         delta = R + gamma v(S',w) - v(S,w);  w <- w + alpha_w delta grad v;
              theta <- theta + alpha_theta I delta grad ln pi(A|S);  I <- gamma I.
Convergence:  With two time scales (critic faster) and compatible features, to a neighbourhood of a stationary
              point, whose size depends on the critic's error (Konda & Tsitsiklis, 2000).
Cost:         O(d) per step, fully online.
Pitfalls:     Bootstrapping adds bias through the critic; if the critic is slow, the actor follows noise. The
              actor can collapse to a deterministic policy early, after which exploration ends.
Use when:     Online or continuing tasks, large or continuous action sets.
Beyond S&B:   Barto, Sutton & Anderson (1983). Sutton et al. (2000) show which critics are compatible, i.e. leave
              the gradient unbiased. Bertsekas & Tsitsiklis (1996), Ch. 6, treat actor-critic as a form of
              approximate policy iteration.
"""

from ...approach_utils.policy_param import PolicyGradientAgent
from ...core.registry import register


@register("actor_critic", book="13.5", kind="control", needs=("features",),
          tags=("policy-gradient", "actor-critic", "td", "linear", "on-policy", "continuous-actions"))
class ActorCritic(PolicyGradientAgent):
    def _begin(self):
        self._I = 1.0

    def _update(self, s, a, r, s2, a2, done):
        (x, xc), (_, xc2) = s, s2
        delta = r + self.gamma * self.w @ xc2 - self.w @ xc
        self.w += self.alpha_w * delta * xc
        self.pi.theta += self.alpha_theta * self._I * delta * self.pi.grad_log(x, a)
        self._I *= self.gamma
