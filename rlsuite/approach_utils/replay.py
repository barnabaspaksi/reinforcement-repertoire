"""Experience replay in preallocated NumPy arrays."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    s: np.ndarray
    a: np.ndarray
    r: np.ndarray
    s2: np.ndarray
    live: np.ndarray  # 1 unless s2 is terminal; truncated transitions are live
    index: np.ndarray
    weight: np.ndarray


class ReplayBuffer:
    """Uniform replay (Lin, 1992). `action_dim=0` stores integer actions."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int = 0):
        self.capacity, self.size, self._next = capacity, 0, 0
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros((capacity, action_dim), np.float32) if action_dim else np.zeros(capacity, np.int64)
        self.r, self.live = np.zeros(capacity, np.float32), np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, done) -> int:
        i = self._next
        self.s[i], self.a[i], self.r[i], self.s2[i], self.live[i] = s, a, r, s2, 0.0 if done else 1.0
        self._next, self.size = (i + 1) % self.capacity, min(self.size + 1, self.capacity)
        return i

    def _batch(self, index, weight) -> Batch:
        return Batch(self.s[index], self.a[index], self.r[index], self.s2[index], self.live[index], index, weight)

    def sample(self, n: int, rng: np.random.Generator) -> Batch:
        return self._batch(rng.integers(self.size, size=n), np.ones(n, np.float32))


class PrioritizedReplay(ReplayBuffer):
    """Proportional prioritisation (Schaul et al., 2016) with a sum tree: O(log n) per update."""

    def __init__(self, capacity, obs_dim, action_dim=0, *, alpha=0.6, beta=0.4, eps=1e-3):
        super().__init__(capacity, obs_dim, action_dim)
        self.alpha, self.beta, self.eps, self._max = alpha, beta, eps, 1.0
        self._leaves = 1 << int(np.ceil(np.log2(capacity)))
        self.tree = np.zeros(2 * self._leaves)

    def _set(self, index: np.ndarray, value: np.ndarray) -> None:
        nodes = np.asarray(index) + self._leaves
        self.tree[nodes] = value
        nodes = np.unique(nodes // 2)
        while nodes[0] >= 1:
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]
            nodes = np.unique(nodes // 2)

    def add(self, *transition) -> int:
        i = super().add(*transition)
        self._set(np.array([i]), np.array([self._max**self.alpha]))
        return i

    def sample(self, n, rng):
        u = (np.arange(n) + rng.random(n)) / n * self.tree[1]  # stratified
        node = np.ones(n, np.int64)
        while node[0] < self._leaves:
            left = self.tree[2 * node]
            right = u >= left
            u = np.where(right, u - left, u)
            node = 2 * node + right
        index = np.minimum(node - self._leaves, self.size - 1)
        p = np.maximum(self.tree[index + self._leaves], 1e-12) / self.tree[1]
        weight = (self.size * p) ** -self.beta
        return self._batch(index, (weight / weight.max()).astype(np.float32))

    def update(self, index: np.ndarray, error: np.ndarray) -> None:
        priority = np.abs(error) + self.eps
        self._max = max(self._max, float(priority.max()))
        self._set(index, priority**self.alpha)
