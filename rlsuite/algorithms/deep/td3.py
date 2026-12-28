"""Twin delayed DDPG (TD3).

Book:         Extends S&B §13.7 and §6.7. Source: Fujimoto, van Hoof & Meger (2018).
Rule:         DDPG with three changes: the target uses the minimum of two critics; clipped noise is added to the
              target action; actor and targets are updated every `policy_delay` critic updates.
Convergence:  Clipped double Q-learning converges in the tabular case under the conditions of Q-learning; no guarantee
              for the deep version.
Cost:         Two critics, fewer actor updates: about the same as DDPG.
Pitfalls:     The minimum underestimates, which can suppress exploration. Exploration remains undirected noise.
Use when:     Off-policy continuous control with a deterministic policy; robust defaults.
Beyond S&B:   The delay is a two-time-scale argument as in actor-critic theory (§13.5; Konda & Tsitsiklis, 2000).
              With a behaviour-cloning term it is a strong offline method (Fujimoto & Gu, 2021).
"""

import torch

from ...approach_utils.nets import polyak
from ...core.registry import register
from .ddpg import DDPG


@register("td3", book="ext 13.7", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay", "actor-critic", "double", "continuous-actions"))
class TD3(DDPG):
    n_critics = 2

    def __init__(self, *args, policy_delay=2, target_noise=0.2, noise_clip=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy_delay, self.target_noise, self.noise_clip, self._updates = policy_delay, target_noise, noise_clip, 0

    def _train(self, s, a, r, s2, live):
        self._updates += 1
        with torch.no_grad():
            eps = (self.target_noise * self._randn(a.shape)).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_target(s2) + eps).clamp(-1, 1)
            y = r + self.gamma * live * self._q(self.critics_target, s2, a2).min(0).values
        self._train_critics(s, a, y)
        if self._updates % self.policy_delay == 0:
            self._train_actor(-self._q(self.critics, s, self.actor(s))[0].mean())
            polyak(self.actor_target, self.actor, self.tau)
            polyak(self.critics_target, self.critics, self.tau)
