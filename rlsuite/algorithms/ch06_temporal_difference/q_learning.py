"""Q-learning: off-policy one-step TD control.

Book:         S&B §6.5 (eq. 6.8 and box).
Rule:         Q(S,A) <- Q(S,A) + alpha [R + gamma max_a Q(S',a) - Q(S,A)].
Convergence:  To q* with probability one for any behaviour that tries all pairs infinitely often, with
              Robbins-Monro steps (Watkins & Dayan, 1992; Tsitsiklis, 1994). It is asynchronous stochastic
              value iteration on q. The sample complexity scales as (1-gamma)^-4, against (1-gamma)^-3 for
              model-based planning (Li et al., 2024).
Cost:         O(A) per step.
Pitfalls:     The max of noisy estimates is biased upwards (see double_q_learning.py). It learns the value of the
              greedy policy, so online reward can be worse than Sarsa's while exploring. Combined with function
              approximation it forms the deadly triad and may diverge (§11.3).
Use when:     Default for tabular control, especially if behaviour data come from elsewhere.
Beyond S&B:   Bertsekas & Tsitsiklis (1996), Ch. 5, include gamma = 1 with proper policies. Regularised forms:
              soft Q-learning (Haarnoja et al., 2017) and advantage learning (Baird, 1995).
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("q_learning", book="6.5", kind="control", needs=("discrete",), tags=("td", "off-policy"))
class QLearning(TabularControl):
    def _update(self, s, a, r, s2, a2, done):
        target = r if done else r + self.gamma * self.Q[s2].max()
        self.Q[s, a] += self._alpha(s, a) * (target - self.Q[s, a])
