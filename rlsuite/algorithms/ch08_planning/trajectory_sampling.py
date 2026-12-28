"""Trajectory sampling: expected updates distributed by simulated on-policy trajectories.

Book:         S&B §8.6.
Rule:         Simulate episodes in the model with the current epsilon-greedy policy and apply the expected
              update Q(s,a) <- r(s,a) + gamma sum_s' p(s'|s,a) max_a' Q(s',a') to each pair met.
Convergence:  To q* on the pairs visited infinitely often; for epsilon > 0 these are all pairs reachable from
              the start states.
Cost:         O(b A) per update for b successors. Focusing gives fast early progress, most of all for large
              state spaces with small branching factors.
Pitfalls:     In the long run it repeats backups of common states that are already correct, and uniform sweeps
              overtake it. Small epsilon starves rare but important states.
Use when:     The state space is too big to sweep and only behaviour from given start states matters.
Beyond S&B:   With function approximation the on-policy distribution is also what makes linear TD stable (§9.4,
              §11.7). See rtdp.py for the version with convergence to optimality on relevant states only.
"""

import numpy as np

from ...approach_utils.policies import epsilon_greedy, sample
from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("trajectory_sampling", book="8.6", kind="solver", needs=("model",), tags=("planning", "on-policy"))
class TrajectorySampling(Planner):
    def __init__(self, mdp, *, updates=50_000, epsilon=0.1, max_steps=1000, seed=None):
        super().__init__(mdp, seed=seed)
        self.updates, self.epsilon, self.max_steps = updates, epsilon, max_steps

    def _solve(self):
        mdp, Q = self.mdp, np.zeros((self.mdp.n_states, self.mdp.n_actions))
        done, length = True, 0
        for _ in range(self.updates):
            if done or length >= self.max_steps:
                s, length = sample(mdp.start, self.rng), 0
            a = sample(epsilon_greedy(Q[s], self.epsilon), self.rng)
            Q[s, a] = mdp.r[s, a] + mdp.gamma * mdp.P_cont[s, a] @ Q.max(1)
            s, _, done = mdp.sample(s, a, self.rng)
            length += 1
        return Solution(Q.max(1), Q, greedy_policy(Q), self.updates)
