"""Q-learning with upper-confidence bonuses.

Book:         Extends S&B §6.5 with the idea of §2.7. Source: Jin et al. (2018); discounted version: Dong et al. (2019).
Rule:         On visit k of (S,A), with H = 1/(1-gamma):  alpha_k = (H+1)/(H+k), bonus b_k = c sqrt(H ln(k+1)/k),
              Qhat(S,A) <- Qhat(S,A) + alpha_k [R + b_k + gamma V(S') - Qhat(S,A)];  Q = min(Q, Qhat);  act greedily.
Convergence:  Regret of order sqrt(H^4 S A T) up to logs in the episodic case with Hoeffding bonuses: the first
              model-free method with sqrt(T) regret. Discounted: PAC with S A/(eps^2 (1-gamma)^7).
Cost:         O(A) per step and O(S A) memory, as Q-learning.
Pitfalls:     The bonus with theoretical constants explores for an unreasonably long time; c is a tuning parameter.
              With alpha = 1/k in place of alpha_k the optimism of early targets is averaged in for ever and
              the bound becomes exponential in H. Rewards should lie in [0, 1]. The final Q still contains bonuses,
              so `act` recommends the most played action instead of the greedy one.
Use when:     Hard-exploration tables where a model is too large to keep.
Beyond S&B:   Count-based bonuses for large spaces use pseudo-counts (Bellemare et al., 2016) or random network
              distillation (Burda et al., 2019).
"""

import numpy as np

from ...approach_utils.online import TabularControl
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("ucb_q_learning", book="ext 6.5", kind="control", needs=("discrete",),
          tags=("exploration", "optimism", "off-policy", "td"))
class UCBQLearning(TabularControl):
    def __init__(self, n_states, n_actions, *, gamma=0.95, c=0.1, r_max=1.0, seed=None):
        if gamma >= 1.0:
            raise ValueError("this version needs gamma < 1")
        self.H = 1.0 / (1.0 - gamma)
        super().__init__(n_states, n_actions, gamma=gamma, q0=r_max * self.H, seed=seed)
        self.c, self.Q_hat = c, self.Q.copy()

    def _select(self, s, obs):
        return argmax(self.Q[s], self.rng)

    def _update(self, s, a, r, s2, a2, done):
        self.N[s, a] += 1
        k = int(self.N[s, a])
        alpha, bonus = (self.H + 1) / (self.H + k), self.c * np.sqrt(self.H * np.log(k + 1) / k)
        target = r + bonus + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q_hat[s, a] += alpha * (target - self.Q_hat[s, a])
        self.Q[s, a] = min(self.Q[s, a], self.Q_hat[s, a])

    def act(self, obs):
        return argmax(self.N[int(obs)], self.rng)
