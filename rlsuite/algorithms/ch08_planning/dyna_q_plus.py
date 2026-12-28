"""Dyna-Q+: Dyna-Q with an exploration bonus for pairs not tried recently.

Book:         S&B §8.3 and its footnote.
Rule:         Planning updates use the reward r + kappa sqrt(tau), where tau is the number of real steps since
              (s, a) was last tried. Untried actions of visited states may be planned too; their initial
              model is a self-loop with reward zero.
Convergence:  None to q*: the bonus never vanishes, so values keep moving. That is intended, because the method
              assumes that the environment may change at any time.
Cost:         As Dyna-Q.
Pitfalls:     In a stationary task the persistent exploration costs reward for ever. kappa must match the
              reward scale; the footnote's optimism interacts with gamma = 1, so prefer gamma < 1.
Use when:     The environment changes, in particular when shortcuts may open up.
Beyond S&B:   For stationary MDPs the principled bonus decays with counts as 1/sqrt(n): R-max, UCBVI (Azar et
              al., 2017); see ext_exploration/. In a Bayesian view the bonus stands in for a belief state.
"""

import numpy as np

from ...core.registry import register
from .dyna_q import DynaQ


@register("dyna_q_plus", book="8.3", kind="control", needs=("discrete",),
          tags=("planning", "model-based", "exploration", "nonstationary"))
class DynaQPlus(DynaQ):
    def __init__(self, *args, kappa=1e-3, **kwargs):
        super().__init__(*args, model="last", **kwargs)
        self.kappa, self.time = kappa, 0
        self.last_tried = np.zeros_like(self.N)

    def _remember(self, s, a, r, s2, done):
        self.time += 1
        for b in range(self.n_actions):
            if (s, b) not in self.model:
                self.seen.append((s, b))
                self.model[s, b] = [(0.0, s, False)]
        self.model[s, a] = [(r, s2, done)]
        self.last_tried[s, a] = self.time

    def _plan(self):
        for i in self.rng.integers(len(self.seen), size=self.planning_steps):
            s, a = self.seen[i]
            tau = self.time - self.last_tried[s, a]
            self._backup(s, a, *self.model[s, a][0], bonus=self.kappa * np.sqrt(tau))
