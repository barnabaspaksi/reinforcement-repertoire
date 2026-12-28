"""PSRL: posterior sampling for reinforcement learning.

Book:         Extends S&B §2.10 and §8.2. Source: Strens (2000); Osband, Russo & Van Roy (2013).
Rule:         At the start of each episode draw an MDP from the posterior (Dirichlet transitions, normal mean
              rewards), solve it, and follow its optimal policy for the whole episode.
Convergence:  Bayesian regret of order H S sqrt(A T) up to logs, improved to H sqrt(S A T) under assumptions on
              the prior (Osband & Van Roy, 2017).
Cost:         One planning problem per episode, O(S^2 A) memory.
Pitfalls:     Resampling at every step destroys the deep, consistent exploration that makes it work. The prior
              matters: a flat Dirichlet over all states believes in jumps everywhere, so a sparse one is used here.
              For continuing tasks the draw must be renewed at a suitable rate (`resample_every`).
Use when:     Small MDPs, few episodes, exploration critical; usually better than bonus methods in practice.
Beyond S&B:   Bootstrapped DQN (Osband et al., 2016) carries the idea to networks. The Bayes-optimal alternative
              plans in the belief MDP (Duff, 2002), which is a POMDP.
"""

import numpy as np

from ...approach_utils.count_model import CountModel, solve_model
from ...approach_utils.online import TabularControl
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("psrl", book="ext 8.2", kind="control", needs=("discrete",),
          tags=("model-based", "exploration", "bayesian"))
class PSRL(TabularControl):
    def __init__(self, n_states, n_actions, *, gamma=0.95, dirichlet=None, prior_mean=0.0, prior_count=1.0,
                 reward_std=1.0, resample_every=None, seed=None):
        super().__init__(n_states, n_actions, gamma=gamma, seed=seed)
        self.model = CountModel(n_states, n_actions)
        self.dirichlet = 1.0 / (n_states + 1) if dirichlet is None else dirichlet
        self.prior_mean, self.prior_count, self.reward_std = prior_mean, prior_count, reward_std
        self.resample_every, self._t = resample_every, 0
        self.sampled_Q = self.Q.copy()

    def _posterior_reward(self):
        n = self.model.n + self.prior_count
        return (self.model.reward_sum + self.prior_count * self.prior_mean) / n, self.reward_std / np.sqrt(n)

    def _resample(self):
        g = self.rng.standard_gamma(self.model.counts + self.dirichlet) + 1e-300
        mean, std = self._posterior_reward()
        self.sampled_Q = solve_model(g / g.sum(-1, keepdims=True), self.rng.normal(mean, std), self.gamma,
                                     np.zeros(self.n_states), tol=1e-4, max_sweeps=1000)

    def _begin(self):
        self._resample()

    def _select(self, s, obs):
        return argmax(self.sampled_Q[s], self.rng)

    def _update(self, s, a, r, s2, a2, done):
        self.model.add(s, a, r, s2, done)
        self._t += 1
        if self.resample_every and self._t % self.resample_every == 0:
            self._resample()

    def _finish(self):
        """`Q` is the solution of the posterior-mean model, used for evaluation."""
        counts = self.model.counts + self.dirichlet
        self.Q = solve_model(counts / counts.sum(-1, keepdims=True), self._posterior_reward()[0], self.gamma,
                             self.Q.max(1), tol=1e-4, max_sweeps=1000)
