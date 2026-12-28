"""Tabular Dyna-Q: direct learning, model learning and planning combined.

Book:         S&B §8.2 (box).
Rule:         After each real step: a Q-learning update, store the outcome in Model(S, A), then
              `planning_steps` Q-learning updates on previously seen pairs drawn at random.
Convergence:  As Q-learning; planning updates only change the order and number of backups. With a wrong model
              it converges to the optimum of the wrong model.
Cost:         `planning_steps` + 1 updates per real step; memory O(number of pairs seen).
Pitfalls:     A model that is optimistic gets corrected, since the agent goes there and finds out. A pessimistic
              one may never be (§8.3), see dyna_q_plus.py. `model="last"` stores the latest outcome and is meant
              for deterministic or changing tasks; "empirical" samples all outcomes seen, for stochastic ones.
Use when:     Real interaction is expensive relative to computation.
Beyond S&B:   Sutton (1990). Experience replay is Dyna with the raw data as a non-parametric model (van Hasselt
              et al., 2019). Learned latent models lead to Dreamer (Hafner et al., 2020).
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("dyna_q", book="8.2", kind="control", needs=("discrete",), tags=("planning", "model-based", "off-policy"))
class DynaQ(TabularControl):
    def __init__(self, *args, planning_steps=10, model="last", **kwargs):
        super().__init__(*args, **kwargs)
        if model not in ("last", "empirical"):
            raise ValueError("model must be 'last' or 'empirical'")
        self.planning_steps, self.model_kind = planning_steps, model
        self.model, self.seen = {}, []  # (s, a) -> list of (r, s2, done); keys in order of discovery

    def _backup(self, s, a, r, s2, done, bonus=0.0):
        target = r + bonus + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q[s, a] += self.alpha(max(int(self.N[s, a]), 1)) * (target - self.Q[s, a])

    def _remember(self, s, a, r, s2, done):
        if (s, a) not in self.model:
            self.seen.append((s, a))
            self.model[s, a] = []
        if self.model_kind == "last":
            self.model[s, a] = [(r, s2, done)]
        else:
            self.model[s, a].append((r, s2, done))

    def _plan(self):
        for i in self.rng.integers(len(self.seen), size=self.planning_steps):
            s, a = self.seen[i]
            outcomes = self.model[s, a]
            j = 0 if len(outcomes) == 1 else int(self.rng.integers(len(outcomes)))
            self._backup(s, a, *outcomes[j])

    def _update(self, s, a, r, s2, a2, done):
        self.N[s, a] += 1
        self._backup(s, a, r, s2, done)
        self._remember(s, a, r, s2, done)
        self._plan()
