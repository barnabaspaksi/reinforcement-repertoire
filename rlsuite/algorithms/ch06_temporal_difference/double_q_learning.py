"""Double Q-learning.

Book:         S&B §6.7 (eq. 6.10 and box).
Rule:         Keep two tables. With probability 1/2 update
              Q1(S,A) += alpha [R + gamma Q2(S', argmax_a Q1(S',a)) - Q1(S,A)], otherwise swap the roles.
              One table selects the action, the other evaluates it. Behave by Q1 + Q2.
Convergence:  To q* under the same conditions as Q-learning (van Hasselt, 2010).
Cost:         Twice the memory; the same time per step. Each table sees half the data.
Pitfalls:     It removes maximisation bias but not bias as such: the estimate is now biased downwards, which can
              discourage useful exploration. With low reward noise it may be slower than Q-learning.
Use when:     Many actions, noisy rewards, or strong bootstrapping, where overestimation propagates.
Beyond S&B:   Double DQN (van Hasselt et al., 2016) reuses the target network as second estimator. TD3 takes the
              minimum of two critics (Fujimoto et al., 2018); see deep/.
"""

import numpy as np

from ...approach_utils.online import TabularControl
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("double_q_learning", book="6.7", kind="control", needs=("discrete",), tags=("td", "off-policy", "double"))
class DoubleQLearning(TabularControl):
    """`Q` holds the average of both tables, so behaviour and evaluation work as in the base class."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Qs = np.stack([self.Q, self.Q])
        self.Ns = np.zeros_like(self.Qs, np.int64)

    def _update(self, s, a, r, s2, a2, done):
        i = int(self.rng.integers(2))
        Q1, Q2 = self.Qs[i], self.Qs[1 - i]
        target = r if done else r + self.gamma * Q2[s2, argmax(Q1[s2], self.rng)]
        self.Ns[i, s, a] += 1
        Q1[s, a] += self.alpha(int(self.Ns[i, s, a])) * (target - Q1[s, a])
        self.Q[s, a] = self.Qs[:, s, a].mean()
