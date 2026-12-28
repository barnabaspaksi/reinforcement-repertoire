"""n-step off-policy learning with per-decision importance sampling and control variates.

Book:         S&B §7.4 (eq. 7.13 for state values, eq. 7.14 for action values).
Rule:         state:   G_{t:h} = rho_t (R_{t+1} + gamma G_{t+1:h}) + (1 - rho_t) V(S_t)
              action:  G_{t:h} = R_{t+1} + gamma [rho_{t+1} (G_{t+1:h} - Q(S_{t+1},A_{t+1})) + Vbar(S_{t+1})]
              with Vbar(s) = sum_a pi(a|s) Q(s,a).
Convergence:  The added terms have expectation zero, so the target stays unbiased. If rho_t = 0 the target
              becomes the current estimate and nothing changes, instead of shrinking the value towards zero.
Cost:         O(n A) per backup.
Pitfalls:     Variance falls only as far as the value estimates are good; early in learning the gain is small.
              Products of ratios remain, so long horizons with distant policies are still difficult.
Use when:     n-step off-policy learning with importance sampling. Always better founded than eq. 7.11.
Beyond S&B:   De Asis & Sutton (2018); the off-policy evaluation analogue is the doubly robust estimator (Jiang &
              Li, 2016). In the lambda setting it becomes §12.9 (ch12_eligibility_traces).
"""

from ...approach_utils.online import NStepMixin, TabularControl, TabularPrediction
from ...core.registry import register


@register("nstep_td_control_variate", book="7.4", kind="prediction", needs=("discrete", "policy"),
          tags=("n-step", "off-policy", "control-variate"))
class NStepTDControlVariate(NStepMixin, TabularPrediction):
    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, s2, a2, done):
        G = 0.0 if done else self.V[s2]
        for k in reversed(window):
            G = k.rho * (k.r + self.gamma * G) + (1.0 - k.rho) * self.V[k.s]
        s = window[0].s
        self.V[s] += self._alpha(s) * (G - self.V[s])


@register("nstep_sarsa_control_variate", book="7.4", kind="control", needs=("discrete",),
          tags=("n-step", "off-policy", "control-variate"))
class NStepSarsaControlVariate(NStepMixin, TabularControl):
    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, s2, a2, done):
        G = 0.0 if done else self.target(s2) @ self.Q[s2]
        for i in range(len(window) - 1, -1, -1):
            k = window[i]
            G = k.r + self.gamma * G
            if i > 0:  # turn G_{i:h} into the bracket used by the transition before it
                pi = self.target(k.s)
                G = pi[k.a] / k.p * (G - self.Q[k.s, k.a]) + pi @ self.Q[k.s]
        s, a = window[0].s, window[0].a
        self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
