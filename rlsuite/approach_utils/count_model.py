"""Empirical model of a finite MDP from visit counts, and a warm-started solver for such models."""

from __future__ import annotations

import numpy as np


class CountModel:
    """Terminations lead to one extra absorbing state with index n_states."""

    def __init__(self, n_states: int, n_actions: int):
        self.nS, self.nA = n_states, n_actions
        self.counts = np.zeros((n_states, n_actions, n_states + 1))
        self.reward_sum = np.zeros((n_states, n_actions))

    @property
    def n(self) -> np.ndarray:
        return self.counts.sum(-1)

    def add(self, s, a, r, s2, done):
        self.counts[s, a, self.nS if done else s2] += 1
        self.reward_sum[s, a] += r


def solve_model(P: np.ndarray, r: np.ndarray, gamma: float, v0: np.ndarray, fixed: np.ndarray | None = None,
                fixed_q: float = 0.0, tol: float = 1e-6, max_sweeps: int = 5000) -> np.ndarray:
    """Q by value iteration. P has shape (S, A, S+1), the last column being termination. Pairs in `fixed` keep
    the value `fixed_q`, which is how optimistic methods treat unknown pairs."""
    v, P = v0.copy(), P[:, :, :-1]
    for _ in range(max_sweeps):
        q = r + gamma * P @ v
        if fixed is not None:
            q = np.where(fixed, fixed_q, q)
        new = q.max(1)
        change, v = np.abs(new - v).max(), new
        if change < tol:
            break
    return q
