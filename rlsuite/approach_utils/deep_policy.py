"""Common parts of the deep on-policy actor-critic methods (A2C, PPO, TRPO)."""

from __future__ import annotations

from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, Normal

from .nets import ObsEncoder, mlp, seed_torch, tensor
from .online import OnlineAgent


class Rollout(NamedTuple):
    s: torch.Tensor
    a: torch.Tensor
    log_p: torch.Tensor
    advantage: torch.Tensor
    ret: torch.Tensor  # target of the critic: advantage + old value


class PolicyNet(nn.Module):
    """Categorical for Discrete actions; for Box, a Gaussian with state-independent log standard deviation."""

    def __init__(self, obs_dim: int, space: gym.Space, hidden):
        super().__init__()
        self.discrete = isinstance(space, gym.spaces.Discrete)
        n = int(space.n) if self.discrete else int(np.prod(space.shape))
        self.net = mlp([obs_dim, *hidden, n], nn.Tanh, out_gain=0.01)
        if not self.discrete:
            self.log_std = nn.Parameter(torch.zeros(n))

    def forward(self, s) -> torch.distributions.Distribution:
        out = self.net(s)
        if self.discrete:
            return Categorical(logits=out)
        return Independent(Normal(out, self.log_std.exp().expand_as(out)), 1)


class OnPolicyActorCritic(OnlineAgent):
    """Collects `n_steps` transitions, computes GAE(lambda) advantages, and calls `_learn(rollout)`.

    GAE (Schulman et al., 2016) is the truncated lambda-return of S&B §12.3 minus the value:
    A_t = delta_t + gamma lam A_{t+1}. It restarts at episode ends; truncated episodes bootstrap from v(S_T).
    Box actions are learned in units where the action range is [-1, 1] and are clipped to it when executed.
    """

    def __init__(self, obs_space: gym.Space, action_space: gym.Space, *, gamma=0.99, lam=0.95, n_steps=1024,
                 hidden=(64, 64), normalize_advantage=True, seed=None):
        super().__init__(gamma=gamma, seed=seed)
        self.generator = seed_torch(seed)
        self.encoder, self.action_space = ObsEncoder(obs_space), action_space
        self.lam, self.n_steps, self.normalize = lam, n_steps, normalize_advantage
        self.actor = PolicyNet(self.encoder.n, action_space, hidden)
        self.critic = mlp([self.encoder.n, *hidden, 1], nn.Tanh, out_gain=1.0)
        self._steps: list[tuple] = []

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(env.observation_space, env.action_space, **kwargs)

    def _encode(self, obs):
        return self.encoder(obs)

    def _execute(self, raw):
        if self.actor.discrete:
            return int(raw)
        low, high = self.action_space.low, self.action_space.high
        a = low + (np.clip(raw, -1.0, 1.0) + 1.0) / 2.0 * (high - low)
        return a.reshape(self.action_space.shape).astype(self.action_space.dtype)

    @torch.no_grad()
    def _select(self, s, obs):
        dist = self.actor(tensor(s))
        if self.actor.discrete:
            raw = torch.multinomial(dist.probs, 1, generator=self.generator)[0]
        else:
            raw = dist.mean + dist.stddev * torch.randn(dist.mean.shape, generator=self.generator)
        self._raw, self._log_p = raw.numpy(), float(dist.log_prob(raw))
        return self._execute(self._raw)

    @torch.no_grad()
    def act(self, obs):
        dist = self.actor(tensor(self.encoder(obs)))
        return self._execute((dist.probs.argmax() if self.actor.discrete else dist.mean).numpy())

    def _update(self, s, a, r, s2, a2, done):
        self._steps.append((s, self._raw, self._log_p, r, s2, done, False))

    def _finish(self):
        self._steps[-1] = (*self._steps[-1][:-1], True)  # the episode ended here, by either cause
        self._maybe_learn()

    def step(self, reward, obs):
        action = super().step(reward, obs)
        if len(self._steps) >= self.n_steps:
            self._maybe_learn()
            action = self._a = self._select(self._s, obs)  # act with the new policy
        return action

    def _maybe_learn(self):
        if len(self._steps) < self.n_steps:
            return
        s, a, log_p, r, s2, done, ended = map(np.array, zip(*self._steps))
        self._steps = []
        with torch.no_grad():
            v = self.critic(tensor(s))[:, 0].numpy().astype(float)
            v2 = self.critic(tensor(s2))[:, 0].numpy() * ~done
        delta, advantage, running = r + self.gamma * v2 - v, np.zeros(len(r)), 0.0
        for t in range(len(r) - 1, -1, -1):
            running = delta[t] + self.gamma * self.lam * (0.0 if ended[t] else running)
            advantage[t] = running
        ret = advantage + v
        if self.normalize:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        self._learn(Rollout(tensor(s), torch.as_tensor(a), tensor(log_p), tensor(advantage), tensor(ret)))

    def _learn(self, batch: Rollout) -> None:
        raise NotImplementedError
