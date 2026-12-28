"""Policy iteration with Bellman residual minimisation on a batch.

Book:         Batch form of S&B §11.5 (naive residual gradient).
Rule:         Evaluate the greedy policy by w = argmin ||F w - r - gamma F' w||^2, i.e. ordinary least squares with
              the regressors F - gamma F'; then improve, as in LSPI.
Convergence:  The least-squares problem always has a solution and never diverges, even off-policy. With exact
              Bellman residual e: ||Q - Q_pi|| <= e/(1-gamma).
Cost:         As LSPI.
Pitfalls:     With stochastic transitions single samples give a biased objective, which adds the variance of the next
              value (§11.5); two successors per pair would be needed. In deterministic problems it is sound.
Use when:     Deterministic dynamics and off-policy data where LSTD systems are ill-conditioned.
Beyond S&B:   Antos, Szepesvari & Munos (2008) remove the bias with an auxiliary function; Scherrer (2010) relates
              it to the TD solution as another projection of the same equation.
"""

import numpy as np

from ...core.registry import register
from .lspi import LSPI


@register("bellman_residual_minimization", book="ext 11.5", kind="batch", needs=("features",),
          tags=("bertsekas", "least-squares", "linear", "off-policy", "control"))
class BellmanResidualMinimization(LSPI):
    def _evaluate(self, F, F2, r):
        D = F - self.gamma * F2
        return np.linalg.solve(D.T @ D + self.ridge * np.eye(F.shape[1]), D.T @ r)
