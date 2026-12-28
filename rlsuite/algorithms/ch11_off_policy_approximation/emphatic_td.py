"""One-step emphatic TD.

Book:         S&B §11.8.
Rule:         M_t = gamma rho_{t-1} M_{t-1} + I_t,   w <- w + alpha M_t rho_t delta_t x_t.
Convergence:  Off-policy stable for linear v: the emphasis reweights states so that the key matrix is positive
              definite again (Sutton, Mahmood & White, 2016); with probability one by Yu (2015).
Cost:         O(d) per step, one weight vector and one step size.
Pitfalls:     M is a product of ratios and has very high, often infinite, variance. On Baird's counterexample the
              expected updates converge, but S&B report that it is nigh impossible to get consistent results
              in simulation. Very small alpha is needed. Even
              on-policy M reaches 1/(1-gamma), so with gamma = 1 it grows with the episode length.
Use when:     Moderate off-policyness and frequent termination or small gamma, which bound the followon trace.
Beyond S&B:   Hallak et al. (2016) bound the variance by a decay parameter at the price of bias. With an accurate
              ratio of state distributions the same stability results without the product (Liu et al., 2018).
"""

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("emphatic_td", book="11.8", kind="prediction", needs=("features", "policy"),
          tags=("emphatic", "linear", "off-policy"))
class EmphaticTD(LinearPrediction):
    def __init__(self, *args, interest=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.interest = interest or (lambda obs: 1.0)

    def _begin(self):
        self.M, self._rho_prev = 0.0, 1.0

    def _select(self, x, obs):
        self._I = float(self.interest(obs))
        return super()._select(x, obs)

    def _update(self, x, a, r, x2, a2, done):
        self.M = self.gamma * self._rho_prev * self.M + self._I
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * self.M * self.rho * delta * x
        self._rho_prev = self.rho
