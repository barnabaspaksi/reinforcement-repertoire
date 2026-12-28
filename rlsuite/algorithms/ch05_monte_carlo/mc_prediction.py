"""Monte Carlo prediction, first-visit or every-visit.

Book:         S&B §5.1 (first-visit MC box); every-visit is discussed there and in §9.3.
Rule:         V(S_t) <- average of the returns G_t that followed visits to S_t.
Convergence:  First-visit averages are i.i.d. and unbiased, with standard error sd(G)/sqrt(n). Every-visit is
              biased but consistent, and often has lower mean squared error early on (Singh & Sutton, 1996).
Cost:         O(1) per step, but learning waits until the episode ends.
Pitfalls:     The variance of G grows with the horizon. It needs episodes that terminate: a time limit cuts the
              return, so here a truncated return is completed with the current estimate V(S_T), which adds
              the bias of an n-step method.
Use when:     Markov property doubtful (no bootstrapping, so aliasing does no extra harm), short episodes, or
              only a few states matter, since the cost per state is independent of |S|.
Beyond S&B:   Batch MC minimises squared error on the data; TD instead gives the certainty-equivalence estimate
              (§6.3). Bertsekas & Tsitsiklis (1996), Ch. 5, analyse the bias of first- and every-visit MC.
"""

from ...approach_utils.online import EpisodicMixin, TabularPrediction
from ...core.registry import register


@register("mc_prediction", book="5.1", kind="prediction", needs=("discrete", "policy"), tags=("monte-carlo",))
class MCPrediction(EpisodicMixin, TabularPrediction):
    def __init__(self, *args, first_visit=True, alpha="1/n", **kwargs):
        super().__init__(*args, alpha=alpha, **kwargs)
        self.first_visit = first_visit

    def _learn_episode(self, steps, s2, done):
        first = {}
        for t, k in enumerate(steps):
            first.setdefault(k.s, t)
        G = 0.0 if done else self.V[s2]
        for t in range(len(steps) - 1, -1, -1):
            s = steps[t].s
            G = steps[t].r + self.gamma * G
            if not self.first_visit or first[s] == t:
                self.V[s] += self._alpha(s) * (G - self.V[s])
