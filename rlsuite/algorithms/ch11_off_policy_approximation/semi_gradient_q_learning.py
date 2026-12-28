"""Semi-gradient Q-learning and off-policy Expected Sarsa with linear function approximation.

Book:         S&B §11.1 (eq. 11.5), §11.3; Q-learning is the case of a greedy target.
Rule:         w <- w + alpha [R + gamma sum_a pi(a|S') q(S',a,w) - q(S,A,w)] grad q(S,A,w).
              `target_epsilon=0` gives the maximum, i.e. Q-learning.
Convergence:  No guarantee: the full deadly triad. Sufficient conditions are strong, e.g. behaviour close to
              greedy (Melo et al., 2008). No divergence is known if b is epsilon-greedy for q itself with
              usual settings (S&B §11.3 calls this an open question), which is how it is mostly run.
Cost:         O(A d) per step.
Pitfalls:     Watch max |q|: growth beyond r_max/(1-gamma) signals divergence. Maximisation bias is amplified by
              generalisation. No importance ratio is needed for one step, but the state distribution stays wrong.
Use when:     Off-policy or replayed data with well-behaved features; otherwise GQ(lambda) or Sarsa.
Beyond S&B:   DQN (deep/dqn.py) stabilises it with a target network and replay (§16.5). Regularisation makes it
              provably stable in some cases (Zhang et al., 2021).
"""

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("semi_gradient_q_learning", book="11.1", kind="control", needs=("features",),
          tags=("td", "linear", "off-policy", "unstable"))
class SemiGradientQLearning(LinearControl):
    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.target(x2) @ (self.W @ x2) - self.W[a] @ x
        self.W[a] += self.alpha * delta * x
