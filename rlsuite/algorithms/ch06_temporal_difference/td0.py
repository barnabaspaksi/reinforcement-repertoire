"""TD(0): one-step temporal-difference prediction.

Book:         S&B §6.1 (eq. 6.2 and box), §6.2.
Rule:         V(S) <- V(S) + alpha [R + gamma V(S') - V(S)].
Convergence:  With probability one to v_pi under Robbins-Monro steps (Dayan, 1992; Jaakkola et al., 1994;
              Tsitsiklis, 1994); in the mean for a small constant alpha, with fluctuations of order alpha.
Cost:         O(1) per step, fully online, no model.
Pitfalls:     Bootstrapping biases early estimates towards V_0, and information moves back one state per visit,
              so sparse rewards propagate slowly (use n-step or traces). It relies on the Markov property.
Use when:     Default for tabular prediction. In practice usually faster than constant-alpha MC on Markov
              problems, although there is no general theorem (S&B §6.2).
Beyond S&B:   Sutton (1988). Bertsekas & Tsitsiklis (1996), Ch. 5, place TD(lambda) as a stochastic version of
              the contraction T^(lambda). Dabney et al. (2020) found distributional variants in dopamine data.
"""

from ...approach_utils.online import TabularPrediction
from ...core.registry import register


@register("td0", book="6.1", kind="prediction", needs=("discrete", "policy"), tags=("td", "on-policy"))
class TD0(TabularPrediction):
    """With a separate `behavior` policy the update is multiplied by rho, which keeps it unbiased."""

    def _update(self, s, a, r, s2, a2, done):
        delta = r + (0.0 if done else self.gamma * self.V[s2]) - self.V[s]
        self.V[s] += self._alpha(s) * self.rho * delta
