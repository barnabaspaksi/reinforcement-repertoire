"""Prioritized sweeping with a learned deterministic model.

Book:         S&B §8.4 (box).
Rule:         Keep a queue of pairs ordered by P = |R + gamma max_a Q(S',a) - Q(S,A)|. Pop the largest, update it,
              then re-insert all predecessors whose priority exceeds `theta`.
Convergence:  It is asynchronous value iteration on the model, so it converges if no pair with an error above
              theta is starved; the final error is governed by theta.
Cost:         O(log queue) per queue operation plus the number of predecessors per update. S&B report gains of
              5 to 10 times over Dyna-Q on maze tasks.
Pitfalls:     For stochastic models the expected update is needed; with samples, priorities chase noise. This
              version stores the latest outcome and is therefore meant for deterministic tasks. Use alpha near 1.
Use when:     Sparse rewards and few predecessors per state, so that changes propagate along narrow paths.
Beyond S&B:   Moore & Atkeson (1993); Peng & Williams (1993). Small backups (van Seijen & Sutton, 2013) reduce the
              cost. The idea reappears as prioritized replay (Schaul et al., 2016), see deep/prioritized_dqn.py.
"""

import heapq
import itertools
from collections import defaultdict

from ...core.registry import register
from .dyna_q import DynaQ


@register("prioritized_sweeping", book="8.4", kind="control", needs=("discrete",), tags=("planning", "model-based"))
class PrioritizedSweeping(DynaQ):
    def __init__(self, *args, theta=1e-4, alpha=0.5, **kwargs):
        super().__init__(*args, model="last", alpha=alpha, **kwargs)
        self.theta = theta
        self.predecessors = defaultdict(set)
        self._heap, self._best, self._tick = [], {}, itertools.count()

    def _push(self, s, a):
        r, s2, done = self.model[s, a][0]
        p = abs(r + (0.0 if done else self.gamma * self.Q[s2].max()) - self.Q[s, a])
        if p > self.theta and p > self._best.get((s, a), 0.0):
            self._best[s, a] = p  # entries with a lower priority stay in the heap and are skipped later
            heapq.heappush(self._heap, (-p, next(self._tick), s, a))

    def _pop(self):
        while self._heap:
            p, _, s, a = heapq.heappop(self._heap)
            if self._best.get((s, a)) == -p:
                del self._best[s, a]
                return s, a
        return None

    def _update(self, s, a, r, s2, a2, done):
        self.N[s, a] += 1
        old = self.model.get((s, a))
        if old and not old[0][2] and old[0][1] != s2:
            self.predecessors[old[0][1]].discard((s, a))
        self._remember(s, a, r, s2, done)
        if not done:
            self.predecessors[s2].add((s, a))
        self._push(s, a)
        for _ in range(self.planning_steps):
            pair = self._pop()
            if pair is None:
                break
            self._backup(*pair, *self.model[pair][0])
            for before in tuple(self.predecessors[pair[0]]):
                self._push(*before)
