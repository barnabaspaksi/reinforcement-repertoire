"""Deep deterministic policy gradient (DDPG).

Book:         Extends S&B §13.7 to deterministic policies. Source: Silver et al. (2014); Lillicrap et al. (2016).
Rule:         Critic: regress Q(s,a) on r + gamma Q'(s', mu'(s')).
              Actor: ascend E[grad_a Q(s,a) at a = mu(s), times grad mu(s)].
              Exploration by Gaussian noise added to mu(s); target networks follow with rate tau.
Convergence:  The deterministic policy gradient theorem holds for the on-policy distribution and compatible critics; the
              deep off-policy version has no guarantee.
Cost:         Two updates per step; no integral over actions, so it scales to many action dimensions.
Pitfalls:     Brittle: the actor exploits errors of the critic, which leads to overestimation and collapse. No
              exploration besides the added noise. Use TD3 or SAC in practice.
Use when:     As the basic form of off-policy continuous control, e.g. for analysis.
Beyond S&B:   For known smooth models the same chain rule gives classical adjoint-based control; Bertsekas (2019)
              treats Q-factors with continuous controls by parametric minimisation in the same way.
"""

import numpy as np
import torch
from torch import nn

from ...approach_utils.nets import ObsEncoder, frozen_copy, mlp, polyak, seed_torch, tensor
from ...approach_utils.online import OnlineAgent
from ...approach_utils.replay import ReplayBuffer
from ...core.registry import register


@register("ddpg", book="ext 13.7", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay", "actor-critic", "continuous-actions"))
class DDPG(OnlineAgent):
    """Actions are handled in [-1, 1]^m and rescaled to the bounds of the action space."""

    n_critics = 1

    def __init__(self, obs_space, action_space, *, gamma=0.99, lr=1e-3, tau=0.005, noise=0.1, batch_size=128,
                 capacity=100_000, warmup=1000, hidden=(128, 128), seed=None):
        super().__init__(gamma=gamma, seed=seed)
        self.generator = seed_torch(seed)
        self.encoder, self.space, self.m = ObsEncoder(obs_space), action_space, int(np.prod(action_space.shape))
        self.tau, self.noise, self.batch_size, self.warmup, self.t = tau, noise, batch_size, warmup, 0
        self.actor = self._make_actor(hidden)
        self.critics = nn.ModuleList(mlp([self.encoder.n + self.m, *hidden, 1]) for _ in range(self.n_critics))
        self.actor_target, self.critics_target = frozen_copy(self.actor), frozen_copy(self.critics)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity, self.encoder.n, self.m)

    @classmethod
    def for_env(cls, env, **kwargs):
        if not hasattr(env.action_space, "low"):
            raise ValueError(f"{cls.__name__} needs a Box action space, got {env.action_space}")
        return cls(env.observation_space, env.action_space, **kwargs)

    def _make_actor(self, hidden):
        return nn.Sequential(mlp([self.encoder.n, *hidden, self.m]), nn.Tanh())

    def _q(self, critics, s, a) -> torch.Tensor:
        """Values of all critics, shape (n_critics, batch)."""
        x = torch.cat([s, a], 1)
        return torch.stack([c(x)[:, 0] for c in critics])

    def _randn(self, shape):
        return torch.randn(shape, generator=self.generator)

    def _encode(self, obs):
        return self.encoder(obs)

    def _rescale(self, u):
        low, high = self.space.low, self.space.high
        a = low + (np.asarray(u).reshape(self.space.shape) + 1.0) / 2.0 * (high - low)
        return a.astype(self.space.dtype)

    def _explore(self, s) -> np.ndarray:
        with torch.no_grad():
            u = self.actor(tensor(s)[None])[0]
            return (u + self.noise * self._randn(u.shape)).clamp(-1, 1).numpy()

    def _select(self, s, obs):
        self._u = self.rng.uniform(-1, 1, self.m) if self.t < self.warmup else self._explore(s)
        return self._rescale(self._u)

    def _update(self, s, a, r, s2, a2, done):
        self.t += 1
        self.buffer.add(s, self._u, r, s2, done)
        if self.t >= self.warmup:
            b = self.buffer.sample(self.batch_size, self.rng)
            self._train(tensor(b.s), tensor(b.a), tensor(b.r), tensor(b.s2), tensor(b.live))

    def _train_critics(self, s, a, y):
        loss = (self._q(self.critics, s, a) - y).pow(2).mean(1).sum()
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()

    def _train_actor(self, loss):
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()

    def _train(self, s, a, r, s2, live):
        with torch.no_grad():
            y = r + self.gamma * live * self._q(self.critics_target, s2, self.actor_target(s2))[0]
        self._train_critics(s, a, y)
        self._train_actor(-self._q(self.critics, s, self.actor(s))[0].mean())
        polyak(self.actor_target, self.actor, self.tau)
        polyak(self.critics_target, self.critics, self.tau)

    def act(self, obs):
        with torch.no_grad():
            return self._rescale(self.actor(tensor(self.encoder(obs))[None])[0].numpy())
