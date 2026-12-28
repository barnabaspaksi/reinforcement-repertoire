"""Off-policy Expected Sarsa(lambda) with importance-sampled traces and control variates.

Book:         S&B §12.9 (eqs. 12.26 to 12.29).
Rule:         delta = R + gamma sum_a pi(a|S') q(S',a) - q(S,A);  z <- gamma lam rho z + grad q(S,A);
              w <- w + alpha delta z, rho = pi(A|S)/b(A|S).
Convergence:  On-policy as Sarsa(lambda) with lower variance. Off-policy it is semi-gradient: safe with a table,
              no guarantee with function approximation.
Cost:         O(A d) per step.
Pitfalls:     With a greedy target rho is 0 or 1/b: traces are cut by exploration, and grow otherwise by 1/b, so
              lam should be moderate. `trace="retrace"` uses min(1, rho) and is much safer.
Use when:     Off-policy control with traces and known behaviour probabilities.
Beyond S&B:   Retrace(lambda) (Munos et al., 2016) converges for the evaluation of arbitrary target policies from
              arbitrary behaviour in the tabular case, and to q* with increasingly greedy targets. Harutyunyan et
              al. (2016) use no correction at all and need lam small.
"""

import numpy as np

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("expected_sarsa_lambda", book="12.9", kind="control", needs=("features",),
          tags=("lambda", "traces", "linear", "off-policy", "control-variate"))
class ExpectedSarsaLambda(LinearControl):
    def __init__(self, *args, lam=0.8, trace="importance", **kwargs):
        super().__init__(*args, **kwargs)
        if trace not in ("importance", "retrace"):
            raise ValueError("trace must be 'importance' or 'retrace'")
        self.lam, self.trace = lam, trace

    def _begin(self):
        self.Z = np.zeros_like(self.W)

    def _coefficient(self, x, a) -> float:
        rho = self.target(x)[a] / self.p
        return min(1.0, rho) if self.trace == "retrace" else rho

    def _update(self, x, a, r, x2, a2, done):
        self.Z *= self.gamma * self.lam * self._coefficient(x, a)
        self.Z[a] += x
        delta = r + self.gamma * self.target(x2) @ (self.W @ x2) - self.W[a] @ x
        self.W += self.alpha * delta * self.Z
