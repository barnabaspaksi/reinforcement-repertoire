"""Sarsa: on-policy one-step TD control.

Book:         S&B §6.4 (eq. 6.7 and box).
Rule:         Q(S,A) <- Q(S,A) + alpha [R + gamma Q(S',A') - Q(S,A)], with A' chosen by the behaviour policy.
Convergence:  To q* with probability one if the policy is GLIE and the steps satisfy Robbins-Monro (Singh et
              al., 2000). For constant epsilon it aims at the best epsilon-soft policy.
Cost:         O(1) per step plus action selection.
Pitfalls:     Sampling A' adds variance that Expected Sarsa removes at the same data cost. The policy keeps
              changing, so 1/n steps are usually too slow; use a constant alpha.
Use when:     Exploration mistakes are costly during learning: it learns the value of its own exploring
              behaviour, hence the safe path in cliff walking (S&B Example 6.6).
Beyond S&B:   Rummery & Niranjan (1994). With linear features Sarsa is more stable than Q-learning, but it can
              chatter within a bounded region (Gordon, 2000) rather than converge.
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("sarsa", book="6.4", kind="control", needs=("discrete",), tags=("td", "on-policy"))
class Sarsa(TabularControl):
    next_action_first = True

    def _update(self, s, a, r, s2, a2, done):
        target = r if done else r + self.gamma * self.Q[s2, a2]
        self.Q[s, a] += self._alpha(s, a) * (target - self.Q[s, a])
