"""Tree-Backup(lambda), or TB(lambda).

Book:         S&B §12.10 (second part).
Rule:         delta = R + gamma sum_a pi(a|S') q(S',a) - q(S,A);  z <- gamma lam pi(A|S) z + grad q(S,A);
              w <- w + alpha delta z.
Convergence:  Tabular: to q_pi for arbitrary behaviour, without importance sampling (Precup, Sutton & Singh, 2000).
              With function approximation it is semi-gradient and has no guarantee off-policy.
Cost:         O(A d) per step.
Pitfalls:     pi(A|S) < 1 shortens the traces even on-policy, by about 1/A for near-uniform policies.
Use when:     Off-policy control with unknown behaviour probabilities and a nearly deterministic target.
Beyond S&B:   In the family of Munos et al. (2016) the trace coefficients are: importance sampling rho, tree
              backup pi, Retrace min(1, rho), Watkins an indicator. All fit `_coefficient`.
"""

from ...approach_utils.online import LinearControl
from ...core.registry import register
from .expected_sarsa_lambda import ExpectedSarsaLambda


@register("tree_backup_lambda", book="12.10", kind="control", needs=("features",),
          tags=("lambda", "traces", "linear", "off-policy"))
class TreeBackupLambda(ExpectedSarsaLambda):
    def __init__(self, *args, lam=0.8, **kwargs):
        LinearControl.__init__(self, *args, **kwargs)
        self.lam = lam

    def _coefficient(self, x, a):
        return self.target(x)[a]
