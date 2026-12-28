"""Expected Sarsa.

Book:         S&B §6.6, eq. 6.9.
Rule:         Q(S,A) <- Q(S,A) + alpha [R + gamma sum_a pi(a|S') Q(S',a) - Q(S,A)].
              `target="behavior"` is on-policy; "greedy" gives exactly Q-learning; a float e evaluates the
              e-greedy policy while behaving with `epsilon`.
Convergence:  As Sarsa on-policy and as Q-learning for a greedy target (van Seijen et al., 2009). The same fixed
              point as Sarsa with smaller variance, so in deterministic problems alpha = 1 can be used.
Cost:         O(A) per step.
Pitfalls:     The gain over Sarsa vanishes when the randomness is in the transitions, not the policy. Needs
              an enumerable action set.
Use when:     Almost always instead of Sarsa when the number of actions is small.
Beyond S&B:   Its n-step off-policy version is tree backup (§7.5). It is the policy-evaluation form of the
              critic in SAC and in expected policy gradients (Ciosek & Whiteson, 2018).
"""

from ...approach_utils.online import TabularControl
from ...approach_utils.policies import epsilon_greedy
from ...core.registry import register


@register("expected_sarsa", book="6.6", kind="control", needs=("discrete",),
          tags=("td", "on-policy", "off-policy"))
class ExpectedSarsa(TabularControl):
    def __init__(self, *args, target="behavior", **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(target, str) and target not in ("behavior", "greedy"):
            raise ValueError("target must be 'behavior', 'greedy', or a number")
        self.on_policy = target == "behavior"
        self.target_epsilon = 0.0 if isinstance(target, str) else float(target)

    def _update(self, s, a, r, s2, a2, done):
        if not done:
            pi = self.behavior(s2) if self.on_policy else epsilon_greedy(self.Q[s2], self.target_epsilon)
            r += self.gamma * pi @ self.Q[s2]
        self.Q[s, a] += self._alpha(s, a) * (r - self.Q[s, a])
