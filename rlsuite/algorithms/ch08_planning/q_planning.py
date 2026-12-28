"""Random-sample one-step tabular Q-planning.

Book:         S&B §8.1 (box); expected against sample updates are compared in §8.5.
Rule:         Repeat: pick (s, a) at random, draw (r, s') from a sample model, apply a Q-learning update.
Convergence:  As Q-learning, to the optimal policy of the model. With one sample per pair and iteration the
              cost to reach accuracy eps is of order S A / ((1-gamma)^4 eps^2) up to logs, whatever the
              branching factor.
Cost:         O(A) per update, against O(b A) for an expected update with b successors.
Pitfalls:     Uniform selection spends most updates on irrelevant or uninformative pairs; see
              prioritized_sweeping.py and trajectory_sampling.py. Errors of the model are inherited.
Use when:     Only a sampler exists, or the branching factor is large.
Beyond S&B:   Kearns & Singh (1999) analyse this generative-model setting. Azar et al. (2013) show that
              estimating the model and solving it exactly needs only the optimal order (1-gamma)^-3.
"""

import numpy as np

from ...approach_utils.schedules import as_schedule
from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("q_planning", book="8.1", kind="solver", needs=("model",), tags=("planning", "sample-model"))
class QPlanning(Planner):
    def __init__(self, mdp, *, updates=200_000, alpha=0.1, seed=None):
        super().__init__(mdp, seed=seed)
        self.updates, self.alpha = updates, as_schedule(alpha)

    def _solve(self):
        mdp, Q = self.mdp, np.zeros((self.mdp.n_states, self.mdp.n_actions))
        N = np.zeros_like(Q, np.int64)
        states = self.rng.choice(np.flatnonzero(~mdp.terminal), self.updates)
        actions = self.rng.integers(mdp.n_actions, size=self.updates)
        for s, a in zip(states.tolist(), actions.tolist()):
            s2, r, done = mdp.sample(s, a, self.rng)
            N[s, a] += 1
            target = r if done else r + mdp.gamma * Q[s2].max()
            Q[s, a] += self.alpha(int(N[s, a])) * (target - Q[s, a])
        return Solution(Q.max(1), Q, greedy_policy(Q), self.updates)
