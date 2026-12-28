"""TD control on afterstates.

Book:         S&B §6.8, and the tic-tac-toe player of §1.5.
Rule:         If the immediate effect y = f(s, a) of a move is known, learn V(y) instead of Q(s, a):
              V(y) <- V(y) + alpha [R + gamma max_{a'} V(f(S', a')) - V(y)].
Convergence:  As for Q-learning: it is Q-learning on a quotient of the state-action space, exact because pairs
              with equal y have the same future.
Cost:         O(number of legal moves) per step. The table is smaller than Q by the number of (s, a) pairs that
              share an afterstate, and all of them learn from each visit.
Pitfalls:     The reward for reaching y must be a function of y or arrive later. The environment must provide
              `afterstates(obs) -> {action: hashable}`, i.e. a partial model.
Use when:     Board games, inventory and queueing problems, where the action acts first and noise follows.
Beyond S&B:   Powell (2011) builds approximate DP on the same idea, the post-decision state. Bertsekas uses it to
              move the expectation outside the minimisation. TD-Gammon (Tesauro, 1995) is the classic use.
"""

import numpy as np

from ...approach_utils.online import OnlineAgent
from ...approach_utils.schedules import as_schedule
from ...core.registry import register


@register("afterstate_td", book="6.8", kind="control", needs=("afterstates",), tags=("td", "games"))
class AfterstateTD(OnlineAgent):
    def __init__(self, afterstates, *, gamma=1.0, alpha=0.1, epsilon=0.1, v0=0.0, seed=None):
        super().__init__(gamma=gamma, seed=seed)
        self.afterstates, self.v0 = afterstates, v0
        self.alpha, self.epsilon = as_schedule(alpha), as_schedule(epsilon)
        self.V, self.N = {}, {}

    @classmethod
    def for_env(cls, env, **kwargs):
        if not hasattr(env.unwrapped, "afterstates"):
            raise ValueError("the environment must define afterstates(obs) -> {action: hashable}")
        return cls(env.unwrapped.afterstates, **kwargs)

    def value(self, y):
        return self.V.get(y, self.v0)

    def _greedy(self, options):
        values = np.array([self.value(y) for y in options.values()])
        best = np.flatnonzero(values == values.max())
        return list(options)[self.rng.choice(best)]

    def _select(self, s, obs):
        options = self.afterstates(obs)
        explore = self.rng.random() < self.epsilon(self.episode)
        a = int(self.rng.choice(list(options))) if explore else self._greedy(options)
        self._y = options[a]
        return a

    def _update(self, s, a, r, s2, a2, done):
        y = self._y
        best = 0.0 if done else max(self.value(y2) for y2 in self.afterstates(s2).values())
        self.N[y] = self.N.get(y, 0) + 1
        self.V[y] = self.value(y) + self.alpha(self.N[y]) * (r + self.gamma * best - self.value(y))

    def act(self, obs):
        return self._greedy(self.afterstates(obs))
