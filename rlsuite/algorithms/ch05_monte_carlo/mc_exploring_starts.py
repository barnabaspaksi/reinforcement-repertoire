"""Monte Carlo control with exploring starts (Monte Carlo ES).

Book:         S&B §5.3 (box).
Rule:         Start each episode with a random state-action pair, follow the greedy policy, and average the
              first-visit returns into Q(S_t, A_t).
Convergence:  It cannot settle on a suboptimal policy, but general convergence was left open by S&B. Tsitsiklis
              (2002) proved it for a variant that updates all pairs equally often; Wang et al. (2022) cover
              further cases and give counterexamples for unequal update rates.
Cost:         O(1) per step after the episode ends.
Pitfalls:     The start distribution must cover every state: this agent only randomises the first action, so
              the environment must supply random starts. Greedy policies may never terminate, so always use a
              time limit; truncated returns are completed with max_a Q(S_T, a).
Use when:     A simulator can be reset to arbitrary states, e.g. card games or offline optimisation.
Beyond S&B:   Bertsekas calls it optimistic policy iteration with Monte Carlo evaluation (Bertsekas &
              Tsitsiklis, 1996, Ch. 5), and stresses exploration of the start states as the key difficulty.
"""

from ...approach_utils.online import EpisodicMixin, TabularControl
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("mc_exploring_starts", book="5.3", kind="control", needs=("discrete",), tags=("monte-carlo",))
class MCExploringStarts(EpisodicMixin, TabularControl):
    def __init__(self, *args, alpha="1/n", **kwargs):
        super().__init__(*args, alpha=alpha, **kwargs)

    def _select(self, s, obs):
        if not self._started:
            self._started = True
            return int(self.rng.integers(self.n_actions))
        return argmax(self.Q[s], self.rng)

    def _begin(self):
        super()._begin()
        self._started = False

    def _learn_episode(self, steps, s2, done):
        first = {}
        for t, k in enumerate(steps):
            first.setdefault((k.s, k.a), t)
        G = 0.0 if done else self.Q[s2].max()
        for t in range(len(steps) - 1, -1, -1):
            s, a = steps[t].s, steps[t].a
            G = steps[t].r + self.gamma * G
            if first[s, a] == t:
                self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
