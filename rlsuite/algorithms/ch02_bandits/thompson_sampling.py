"""Thompson sampling (posterior sampling) for Bernoulli and Gaussian bandits.

Book:         S&B §2.10 mentions posterior sampling and Bayesian methods in the chapter summary.
Rule:         Draw a mean for every arm from its posterior and play the largest draw.
              bernoulli: Beta(1 + successes, 1 + failures).  gaussian: N(prior, s0^2) prior, known noise s.
Convergence:  Matches the Lai-Robbins lower bound for Bernoulli arms (Kaufmann et al., 2012; Agrawal &
              Goyal, 2012). The Bayesian regret is O(sqrt(k T log k)) (Russo & Van Roy, 2016, by an
              information-ratio argument).
Cost:         O(k) per play for conjugate models; sampling dominates otherwise.
Pitfalls:     An overconfident prior or noise model leads to under-exploration. It is not suited to pure
              exploration (best-arm identification), nor when the value of information needs planning.
Use when:     A sensible likelihood is available; delayed or batched feedback; usually strong in practice.
Beyond S&B:   Thompson (1933). The MDP version is posterior sampling RL (Strens, 2000; Osband et al., 2013),
              see ext_exploration/psrl.py. The Bayes-optimal discounted policy is the Gittins index.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("thompson_bandit", book="ext 2.10", kind="bandit", tags=("bayesian", "regret"))
class ThompsonSampling(BanditAgent):
    def __init__(self, k, *, model="gaussian", noise=1.0, prior_mean=0.0, prior_std=1.0, seed=None):
        super().__init__(k, seed=seed)
        if model not in ("gaussian", "bernoulli"):
            raise ValueError("model must be 'gaussian' or 'bernoulli'")
        self.model, self.noise = model, noise
        self.prior_mean, self.prior_prec = prior_mean, 1.0 / prior_std**2
        self.total = np.zeros(k)  # sum of rewards per arm

    def _posterior(self):
        prec = self.prior_prec + self.N / self.noise**2
        mean = (self.prior_prec * self.prior_mean + self.total / self.noise**2) / prec
        return mean, 1.0 / np.sqrt(prec)

    def _choose(self, obs):
        if self.model == "bernoulli":
            draw = self.rng.beta(1.0 + self.total, 1.0 + self.N - self.total)
        else:
            draw = self.rng.normal(*self._posterior())
        return argmax(draw, self.rng)

    def _learn(self, obs, a, r):
        if self.model == "bernoulli" and r not in (0.0, 1.0):
            raise ValueError("the Bernoulli model needs rewards in {0, 1}")
        self.total[a] += r
        self.Q = self._posterior()[0] if self.model == "gaussian" else (1 + self.total) / (2 + self.N)
