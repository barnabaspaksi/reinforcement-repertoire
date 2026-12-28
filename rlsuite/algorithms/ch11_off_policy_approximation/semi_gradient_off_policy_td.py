"""Off-policy semi-gradient TD(0) with importance sampling.

Book:         S&B §11.1 (eq. 11.2), §11.2 (divergence, Baird's counterexample), §11.3 (the deadly triad).
Rule:         w <- w + alpha rho [R + gamma w'x' - w'x] x, rho = pi(A|S)/b(A|S).
Convergence:  Not guaranteed. rho corrects the actions but not the distribution of states, so the matrix
              A = E_b[rho x (x - gamma x')'] may have eigenvalues with negative real part, and then w diverges
              for every positive step size, even with expected updates. Tabular features are safe.
Cost:         O(d) per step.
Pitfalls:     Divergence arises from combining function approximation, bootstrapping and off-policy data. No one
              of the three is to blame. It may look fine for a long time when gamma is moderate.
Use when:     State distributions of pi and b are close, or as the unstable reference case.
Beyond S&B:   Baird (1995); Tsitsiklis & Van Roy (1997). Bertsekas & Tsitsiklis (1996), Ch. 6, show the same for
              approximate value iteration. Remedies: tdc.py, gtd2.py, emphatic_td.py, or averagers.
"""

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("semi_gradient_off_policy_td", book="11.1", kind="prediction", needs=("features", "policy"),
          tags=("td", "linear", "off-policy", "unstable"))
class SemiGradientOffPolicyTD(LinearPrediction):
    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * self.rho * delta * x
