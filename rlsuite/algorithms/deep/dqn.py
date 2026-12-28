"""Deep Q-network (DQN).

Book:         S&B §16.5 (Mnih et al., 2013, 2015); the instability it fights is the deadly triad of §11.3.
Rule:         Minimise (r + gamma max_a' Q(s',a'; w-) - Q(s,a; w))^2 on minibatches from a replay buffer; the target
              weights w- are a delayed copy of w.
Convergence:  No guarantee. It is approximate fitted Q-iteration: each period of the target network is one inner
              regression, so the bounds of fitted_q_iteration.py apply if the regressions are accurate.
Cost:         `gradient_steps` minibatches every `train_every` environment steps; memory for the replay buffer.
Pitfalls:     Overestimation (double_dqn.py), sensitivity to reward scale, slow tracking if targets change rarely and
              soft divergence if often. Performance varies greatly between seeds. Network plasticity can decay.
Use when:     Discrete actions, high-dimensional observations, plentiful simulated data.
Beyond S&B:   Replay: Lin (1992); neural fitted Q: Riedmiller (2005). Components that add up (Rainbow, Hessel et
              al., 2018) are separate scripts here: double, dueling, prioritized and distributional.
"""

import numpy as np
import torch
from torch.nn import functional as F

from ...approach_utils.nets import ObsEncoder, frozen_copy, mlp, seed_torch, tensor
from ...approach_utils.online import OnlineAgent, _discrete
from ...approach_utils.replay import ReplayBuffer
from ...approach_utils.schedules import Linear, as_schedule
from ...core.registry import register


@register("dqn", book="16.5", kind="control", needs=("torch",), tags=("deep", "off-policy", "replay"))
class DQN(OnlineAgent):
    """`epsilon` is a schedule of the number of environment steps. Hooks: `_make_net`, `_next_value`, `_loss`."""

    def __init__(self, obs_space, n_actions, *, gamma=0.99, lr=1e-3, epsilon=None, batch_size=64,
                 capacity=50_000, warmup=1000, train_every=1, gradient_steps=1, target_every=500, hidden=(128, 128),
                 seed=None):
        super().__init__(gamma=gamma, seed=seed)
        seed_torch(seed)
        self.encoder, self.n_actions, self.hidden = ObsEncoder(obs_space), n_actions, hidden
        self.epsilon = Linear(1.0, 0.05, 10_000) if epsilon is None else as_schedule(epsilon)
        self.batch_size, self.warmup = batch_size, warmup
        self.train_every, self.gradient_steps, self.target_every = train_every, gradient_steps, target_every
        self.net = self._make_net()
        self.target_net = frozen_copy(self.net)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buffer = self._make_buffer(capacity)
        self.t = 0

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(env.observation_space, _discrete(env.action_space, "action"), **kwargs)

    def _make_net(self):
        return mlp([self.encoder.n, *self.hidden, self.n_actions])

    def _make_buffer(self, capacity):
        return ReplayBuffer(capacity, self.encoder.n)

    def _values(self, net, s) -> torch.Tensor:
        """Action values of shape (batch, n_actions)."""
        return net(s)

    def _next_value(self, s2) -> torch.Tensor:
        return self._values(self.target_net, s2).max(1).values

    def _loss(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Loss per sample and TD error per sample."""
        with torch.no_grad():
            y = tensor(batch.r) + self.gamma * tensor(batch.live) * self._next_value(tensor(batch.s2))
        q = self._values(self.net, tensor(batch.s)).gather(1, torch.as_tensor(batch.a)[:, None])[:, 0]
        return F.smooth_l1_loss(q, y, reduction="none"), (y - q).detach()

    def _after(self, batch, error) -> None: ...

    def _encode(self, obs):
        return self.encoder(obs)

    def _greedy(self, s) -> int:
        with torch.no_grad():
            return int(self._values(self.net, tensor(s)[None])[0].argmax())

    def _select(self, s, obs):
        if self.rng.random() < self.epsilon(self.t):
            return int(self.rng.integers(self.n_actions))
        return self._greedy(s)

    def _update(self, s, a, r, s2, a2, done):
        self.t += 1
        self.buffer.add(s, a, r, s2, done)
        if self.t >= self.warmup and self.t % self.train_every == 0:
            for _ in range(self.gradient_steps):
                self._train()
        if self.t % self.target_every == 0:
            self.target_net.load_state_dict(self.net.state_dict())

    def _train(self):
        batch = self.buffer.sample(self.batch_size, self.rng)
        loss, error = self._loss(batch)
        self.optimizer.zero_grad()
        (tensor(batch.weight) * loss).mean().backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()
        self._after(batch, error)

    def act(self, obs):
        return self._greedy(self.encoder(obs))

    def q(self, obs) -> np.ndarray:
        with torch.no_grad():
            return self._values(self.net, tensor(self.encoder(obs))[None])[0].numpy()
