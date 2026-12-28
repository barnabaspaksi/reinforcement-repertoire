"""Sarsa(lambda) with accumulating or replacing traces.

Book:         S&B §12.7 (eqs. 12.15 to 12.17, box for binary features).
Rule:         z <- gamma lam z + grad q(S,A,w);  w <- w + alpha [R + gamma q(S',A') - q(S,A)] z.
Convergence:  For control as semi-gradient Sarsa: bounded, possibly chattering. For fixed policies as TD(lambda).
Cost:         O(A d) per step for dense traces.
Pitfalls:     Large lam with large alpha is unstable, more so with accumulating traces. `clear_others=True` also
              zeroes the traces of the other actions for active features, which often helps with replacing
              traces.
Use when:     Sparse-reward control with binary features. One success strengthens the whole path to it.
Beyond S&B:   Rummery (1995); Singh & Sutton (1996) for replacing traces. See true_online_sarsa.py for the exact
              version, usually the better default.
"""

import numpy as np

from ...approach_utils.features import require_binary
from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("sarsa_lambda", book="12.7", kind="control", needs=("features",),
          tags=("lambda", "traces", "linear", "on-policy"))
class SarsaLambda(LinearControl):
    next_action_first = True

    def __init__(self, *args, lam=0.9, trace="replacing", clear_others=False, **kwargs):
        super().__init__(*args, **kwargs)
        if trace not in ("accumulating", "replacing"):
            raise ValueError("trace must be 'accumulating' or 'replacing'")
        self.lam, self.replacing, self.clear_others = lam, trace == "replacing", clear_others

    def _begin(self):
        self.Z = np.zeros_like(self.W)

    def _update(self, x, a, r, x2, a2, done):
        self.Z *= self.gamma * self.lam
        if self.replacing:
            require_binary(x)
            if self.clear_others:
                self.Z[:, x != 0] = 0.0
            self.Z[a, x != 0] = 1.0
        else:
            self.Z[a] += x
        delta = r + self.gamma * self.W[a2] @ x2 - self.W[a] @ x
        self.W += self.alpha * delta * self.Z
