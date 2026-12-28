"""Memory-based prediction: nearest neighbours and locally weighted regression on stored returns.

Book:         S&B §9.9.
Rule:         Store (x(s), G) for each visited state. To query s, find the k nearest examples and return their
              average ("average"), a distance-weighted average ("weighted"), or a local linear fit ("linear").
Convergence:  k-nearest-neighbour regression is consistent if k -> inf and k/n -> 0; the rate is of order
              n^(-1/(d+2)) for Lipschitz functions, i.e. subject to the curse of dimensionality.
Cost:         O(1) to learn, O(n d) per query here by brute force; k-d trees help for small d. Memory grows with
              the data; `capacity` keeps the latest examples.
Pitfalls:     Depends entirely on the metric, so scale the features. Local linear fits extrapolate badly near the
              edge of the data. Averaging many stochastic returns needs large k.
Use when:     Little is known about the form of v, d is small, and accuracy is needed only near visited states.
Beyond S&B:   Atkeson, Moore & Schaal (1997). Averagers of this type are non-expansions, so they remain stable
              inside dynamic programming (Gordon, 1995). Episodic control (Blundell et al., 2016) is similar.
"""

from collections import deque

import numpy as np

from ...approach_utils.online import EpisodicMixin, LinearPrediction
from ...core.registry import register


@register("memory_based", book="9.9", kind="prediction", needs=("features", "policy"),
          tags=("monte-carlo", "nonparametric", "on-policy"))
class MemoryBased(EpisodicMixin, LinearPrediction):
    """`features` acts as the embedding in which Euclidean distances are taken."""

    def __init__(self, *args, k=10, mode="weighted", capacity=100_000, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("average", "weighted", "linear"):
            raise ValueError("mode must be 'average', 'weighted' or 'linear'")
        self.k, self.mode, self.memory = k, mode, deque(maxlen=capacity)
        self._arrays = None

    def _learn_episode(self, steps, x2, done):
        G = self._predict(x2) if not done and self.memory else 0.0
        for k in reversed(steps):
            G = k.r + self.gamma * G
            self.memory.append((k.s, G))
        self._arrays = None

    def _predict(self, x):
        if not self.memory:
            return 0.0
        if self._arrays is None:
            self._arrays = np.array([m[0] for m in self.memory]), np.array([m[1] for m in self.memory])
        X, g = self._arrays
        d = np.linalg.norm(X - x, axis=1)
        near = np.argpartition(d, self.k - 1)[: self.k] if len(d) > self.k else np.arange(len(d))
        if self.mode == "average":
            return float(g[near].mean())
        h = d[near].max() + 1e-12
        weight = np.exp(-0.5 * (2 * d[near] / h) ** 2)
        if self.mode == "weighted":
            return float(weight @ g[near] / weight.sum())
        Z = np.column_stack([np.ones(len(near)), X[near] - x])
        ZW = Z.T * weight
        return float(np.linalg.solve(ZW @ Z + 1e-6 * np.eye(Z.shape[1]), ZW @ g[near])[0])

    def value(self, obs):
        return self._predict(self.features(obs))
