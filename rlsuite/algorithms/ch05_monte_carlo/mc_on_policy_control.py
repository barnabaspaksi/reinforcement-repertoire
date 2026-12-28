"""On-policy first-visit Monte Carlo control for epsilon-soft policies.

Book:         S&B §5.4 (box).
Rule:         Average first-visit returns into Q(S_t, A_t); behave epsilon-greedily with respect to Q.
Convergence:  Policy improvement holds within the epsilon-soft class, so for fixed epsilon the target is the
              best epsilon-soft policy, not pi*. With epsilon_k = 1/k it is GLIE and aims at pi*.
Cost:         O(1) per step after the episode ends.
Pitfalls:     Sample averages (alpha="1/n") weight returns from old, poor policies as much as new ones, so
              control is often faster with a constant alpha. Early random policies may produce very long
              episodes; truncated returns are completed with the expected value of Q under the behaviour.
Use when:     Short episodic tasks, or as a check on bootstrapped methods when states are aliased.
Beyond S&B:   Bertsekas (2019), Ch. 5, describes the policy oscillation that greedy improvement on noisy or
              approximate values causes. TD variants of this scheme are Sarsa and Expected Sarsa.
"""

from ...approach_utils.online import EpisodicMixin, TabularControl
from ...core.registry import register


@register("mc_on_policy_control", book="5.4", kind="control", needs=("discrete",),
          tags=("monte-carlo", "on-policy"))
class MCOnPolicyControl(EpisodicMixin, TabularControl):
    def __init__(self, *args, alpha="1/n", **kwargs):
        super().__init__(*args, alpha=alpha, **kwargs)

    def _learn_episode(self, steps, s2, done):
        first = {}
        for t, k in enumerate(steps):
            first.setdefault((k.s, k.a), t)
        G = 0.0 if done else self.behavior(s2) @ self.Q[s2]
        for t in range(len(steps) - 1, -1, -1):
            s, a = steps[t].s, steps[t].a
            G = steps[t].r + self.gamma * G
            if first[s, a] == t:
                self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
