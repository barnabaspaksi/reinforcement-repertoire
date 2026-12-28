"""DQN with prioritized experience replay.

Book:         Combines S&B §8.4 (prioritized sweeping) with §16.5.
Rule:         Sample transition i with probability proportional to (|delta_i| + eps)^alpha and weight its loss by
              (n p_i)^-beta, normalised by the largest weight. Double DQN targets.
Convergence:  As DQN. For beta = 1 the weights undo the bias of the sampling; for smaller beta the fixed point is
              shifted. In linear terms, prioritisation changes the state distribution, hence the solution.
Cost:         O(log n) per insertion and update by a sum tree.
Pitfalls:     Priorities are stale, and noisy rewards keep a high |delta|, so noise is replayed over and over.
              Usually needs a smaller learning rate than uniform replay.
Use when:     Rare informative transitions, e.g. sparse rewards.
Beyond S&B:   Schaul et al. (2016). Ablations of Rainbow (Hessel et al., 2018) rank it among the most useful parts.
              Fujimoto et al. (2020) show the equivalence of prioritised sampling and a change of the loss.
"""

from ...approach_utils.replay import PrioritizedReplay
from ...core.registry import register
from .double_dqn import DoubleDQN


@register("prioritized_dqn", book="ext 8.4", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay"))
class PrioritizedDQN(DoubleDQN):
    def __init__(self, *args, priority_alpha=0.6, priority_beta=0.4, **kwargs):
        self._priority = {"alpha": priority_alpha, "beta": priority_beta}
        super().__init__(*args, **kwargs)

    def _make_buffer(self, capacity):
        return PrioritizedReplay(capacity, self.encoder.n, **self._priority)

    def _after(self, batch, error):
        self.buffer.update(batch.index, error.numpy())
