"""Heuristic search: depth-limited expectimax from the current state.

Book:         S&B §8.9.
Rule:         Expand the tree of all actions and successors to `depth`, put V at the leaves, back up expectations
              and maxima, and play the best root action. `learn=True` also stores the backed-up root value
              in V, so repeated visits improve the leaves.
Convergence:  If ||V - v*|| <= eps, the depth-d lookahead policy loses at most 2 gamma^d eps / (1-gamma)
              (Bertsekas, 2019, Ch. 5). Depth is thus worth a factor gamma per level.
Cost:         O((bA)^d) for the tree. Here states met at the same depth are shared, so at most O(d S A b).
Pitfalls:     Depth is not always better for inaccurate V: a deeper maximum can exploit larger errors. With
              gamma near 1 the guarantee is weak. Nothing is remembered between moves unless `learn=True`.
Use when:     A model, a decent value function and time to think at each decision.
Beyond S&B:   Bertsekas (2022) reads lookahead as a Newton step for the Bellman equation starting at V; deeper
              trees bring the start of the step closer to v*. See mcts.py for selective, sampled trees.
"""

import numpy as np

from ...approach_utils.online import OnlineAgent
from ...approach_utils.policies import argmax
from ...core.mdp import mdp_from_env
from ...core.registry import register


@register("heuristic_search", book="8.9", kind="control", needs=("model",), tags=("planning", "decision-time"))
class HeuristicSearch(OnlineAgent):
    def __init__(self, mdp, *, depth=3, V=None, learn=True, seed=None):
        super().__init__(gamma=mdp.gamma, seed=seed)
        self.mdp, self.depth, self.learn = mdp, depth, learn
        self.V = np.zeros(mdp.n_states) if V is None else np.array(V, float)

    @classmethod
    def for_env(cls, env, *, gamma=None, **kwargs):
        return cls(mdp_from_env(env, gamma), **kwargs)

    def search(self, s: int) -> np.ndarray:
        """Root action values of the depth-limited tree."""
        layers = [np.array([s])]
        for _ in range(self.depth - 1):
            layers.append(np.flatnonzero(self.mdp.P_cont[layers[-1]].any((0, 1))))
        v = self.V
        for states in reversed(layers[1:]):
            new = self.V.copy()
            new[states] = (self.mdp.r[states] + self.gamma * self.mdp.P_cont[states] @ v).max(1)
            v = new
        return self.mdp.q_state(s, v)

    def _encode(self, obs):
        return int(obs)

    def _select(self, s, obs):
        q = self.search(s)
        if self.learn:
            self.V[s] = q.max()
        return argmax(q, self.rng)

    def _update(self, s, a, r, s2, a2, done):
        """The model is known; learning happens in `_select`."""

    def act(self, obs):
        return argmax(self.search(int(obs)), self.rng)
