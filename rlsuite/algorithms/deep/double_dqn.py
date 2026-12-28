"""Double DQN.

Book:         Combines S&B §6.7 (double learning) with §16.5.
Rule:         Target r + gamma Q(s', argmax_a Q(s',a; w); w-): the online network selects, the target network
              evaluates.
Convergence:  As DQN, none guaranteed; the overestimation of the maximum is reduced, not eliminated, because the two
              networks are correlated copies.
Cost:         One extra forward pass per update.
Pitfalls:     Can underestimate. Little effect if there are few actions or little noise.
Use when:     Practically always instead of plain DQN.
Beyond S&B:   van Hasselt, Guez & Silver (2016). Clipped double Q-learning takes the minimum of two critics and is
              more pessimistic; see td3.py.
"""

from ...core.registry import register
from .dqn import DQN


@register("double_dqn", book="ext 16.5", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay", "double"))
class DoubleDQN(DQN):
    def _next_value(self, s2):
        best = self._values(self.net, s2).argmax(1, keepdim=True)
        return self._values(self.target_net, s2).gather(1, best)[:, 0]
