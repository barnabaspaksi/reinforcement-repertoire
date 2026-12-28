"""Kernel-based prediction by kernel ridge regression on Monte Carlo returns.

Book:         S&B §9.10, eq. 9.23: v(s) = sum_{s' in D} k(s, s') g(s').
Rule:         g = (K + ridge I)^-1 G on the stored pairs (x(s), G). The kernel is a Gaussian with `width`, or any
              function k(X, Y) that returns the Gram matrix.
Convergence:  For universal kernels and ridge/n -> 0 at a suitable rate, to the conditional mean of G. A linear
              kernel gives ordinary linear regression: k(s, s') = x(s)'x(s') (§9.10).
Cost:         O(n^3) per refit and O(n) per query; hence the cap `capacity`, which keeps the latest examples.
Pitfalls:     Width and ridge must be chosen, e.g. by the marginal likelihood. Returns within an episode are
              correlated, so the implied Gaussian-process error bars are too narrow.
Use when:     Smooth value functions and at most a few thousand samples.
Beyond S&B:   Ormoneit & Sen (2002) prove convergence of kernel-based RL. GPTD (Engel et al., 2005) models the
              Bellman residuals with a Gaussian process and so bootstraps.
"""

from collections import deque

import numpy as np

from ...approach_utils.online import EpisodicMixin, LinearPrediction
from ...core.registry import register


class GaussianKernel:
    def __init__(self, width):
        self.width = width

    def __call__(self, X, Y):
        d2 = (X**2).sum(1)[:, None] + (Y**2).sum(1)[None] - 2 * X @ Y.T
        return np.exp(-np.maximum(d2, 0.0) / (2 * self.width**2))


@register("kernel_ridge", book="9.10", kind="prediction", needs=("features", "policy"),
          tags=("monte-carlo", "nonparametric", "on-policy"))
class KernelRidge(EpisodicMixin, LinearPrediction):
    def __init__(self, *args, width=1.0, kernel=None, ridge=1.0, capacity=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel, self.ridge = kernel or GaussianKernel(width), ridge
        self.memory = deque(maxlen=capacity)
        self._fit = None

    def _learn_episode(self, steps, x2, done):
        G = self._predict(x2) if not done else 0.0
        for k in reversed(steps):
            G = k.r + self.gamma * G
            self.memory.append((k.s, G))
        self._fit = None

    def _predict(self, x):
        if not self.memory:
            return 0.0
        if self._fit is None:
            X, G = np.array([m[0] for m in self.memory]), np.array([m[1] for m in self.memory])
            mean = G.mean()
            K = self.kernel(X, X) + self.ridge * np.eye(len(G))
            self._fit = X, mean, np.linalg.solve(K, G - mean)
        X, mean, g = self._fit
        return float(mean + self.kernel(x[None], X)[0] @ g)

    def value(self, obs):
        return self._predict(self.features(obs))
