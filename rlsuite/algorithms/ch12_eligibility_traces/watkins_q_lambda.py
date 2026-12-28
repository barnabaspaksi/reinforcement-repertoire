"""Watkins's Q(lambda).

Book:         S&B §12.10 (first part).
Rule:         Q-learning error with a trace that is cut after every non-greedy action:
              z <- 1{A greedy in S} gamma lam z + grad q(S,A);  w <- w + alpha [R + gamma max q(S') - q(S,A)] z.
Convergence:  Tabular: to q*, shown by Munos et al. (2016) for behaviour that becomes greedy. Linear: none
              guaranteed.
Cost:         O(A d) per step.
Pitfalls:     With much exploration the traces are cut so often that little is gained over one-step Q-learning.
Use when:     Off-policy control with little exploration, when the behaviour probabilities are not needed.
Beyond S&B:   Watkins (1989). Peng's Q(lambda) (Peng & Williams, 1996) never cuts and learns faster, but to a
              mixture of greedy and behaviour values (Kozuno et al., 2021).
"""

from ...approach_utils.online import LinearControl
from ...core.registry import register
from .expected_sarsa_lambda import ExpectedSarsaLambda


@register("watkins_q_lambda", book="12.10", kind="control", needs=("features",),
          tags=("lambda", "traces", "linear", "off-policy"))
class WatkinsQLambda(ExpectedSarsaLambda):
    def __init__(self, *args, lam=0.8, **kwargs):
        LinearControl.__init__(self, *args, target_epsilon=0.0, **kwargs)
        self.lam = lam

    def _coefficient(self, x, a):
        q = self.W @ x
        return float(q[a] == q.max())
