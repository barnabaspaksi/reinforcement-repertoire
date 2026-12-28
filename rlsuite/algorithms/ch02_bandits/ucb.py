"""Upper-confidence-bound action selection (UCB1).

Book:         S&B §2.7, eq. 2.10.
Rule:         A_t = argmax_a Q_t(a) + c sqrt(ln t / N_t(a)); arms with N = 0 come first.
Convergence:  For rewards in [0, 1] and c = sqrt(2), the expected regret is at most
              sum_{a: d_a>0} 8 ln T / d_a + O(k) (Auer et al., 2002): logarithmic, hence rate optimal up to
              constants. The bound is distribution dependent; the worst case is O(sqrt(k T ln T)).
Cost:         O(k) per play.
Pitfalls:     The bonus assumes bounded or sub-Gaussian rewards, so scale c with the reward range. It needs
              stationarity: use discounted or sliding-window counts otherwise (Garivier & Moulines, 2011).
              Visit counts do not generalise, which is why it is hard to carry over to large state spaces.
Use when:     Stationary stochastic arms with a known reward scale, when a guarantee matters.
Beyond S&B:   kl_ucb.py reaches the Lai-Robbins constant. The same bonus at tree nodes gives UCT
              (Kocsis & Szepesvari, 2006), see ch08_planning/mcts.py.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("ucb_bandit", book="2.7", kind="bandit", tags=("optimism", "regret"))
class UCB1(BanditAgent):
    def __init__(self, k, *, c=2.0, seed=None):
        super().__init__(k, seed=seed)
        self.c = c

    def _choose(self, obs):
        if (self.N == 0).any():
            return argmax(-self.N.astype(float), self.rng)
        return argmax(self.Q + self.c * np.sqrt(np.log(self.t + 1) / self.N), self.rng)

    def _learn(self, obs, a, r):
        self.Q[a] += (r - self.Q[a]) / self.N[a]
