"""Soft actor-critic (SAC).

Book:         Extends S&B §13.5 and §13.7. Source: Haarnoja et al. (2018a, 2018b).
Rule:         Maximise E sum gamma^t [r + temp * H(pi(.|s))].
              Critics: r + gamma [min_i Q_i'(s',a') - temp ln pi(a'|s')].
              Actor: minimise E[temp ln pi(a|s) - min_i Q_i(s,a)] through a = tanh(mu + sigma * noise).
              The temperature is adapted so that the entropy stays near `target_entropy` (default: -dim A).
Convergence:  Soft policy iteration converges to the optimal policy of the entropy-regularised problem in the tabular
              case. This differs from pi* by an amount that vanishes with the temperature.
Cost:         Two critics plus actor and temperature updates in each step.
Pitfalls:     The solution depends on the reward scale through the temperature. The tanh correction of the log density
              is numerically delicate and is written here in the stable softplus form.
Use when:     Default for off-policy continuous control; better exploration and less tuning than DDPG.
Beyond S&B:   Maximum-entropy control: Ziebart (2010); Levine (2018) as probabilistic inference; Todorov (2009) for
              linearly solvable MDPs. Geist et al. (2019) give the theory of regularised MDPs.
"""

import math

import torch
from torch.nn import functional as F

from ...approach_utils.nets import mlp, polyak, tensor
from ...core.registry import register
from .ddpg import DDPG


@register("sac", book="ext 13.7", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay", "actor-critic", "double", "entropy", "continuous-actions"))
class SAC(DDPG):
    n_critics = 2

    def __init__(self, *args, target_entropy=None, lr=1e-3, **kwargs):
        super().__init__(*args, lr=lr, **kwargs)
        self.target_entropy = -float(self.m) if target_entropy is None else target_entropy
        self.log_temp = torch.zeros((), requires_grad=True)
        self.temp_opt = torch.optim.Adam([self.log_temp], lr=lr)

    def _make_actor(self, hidden):
        return mlp([self.encoder.n, *hidden, 2 * self.m])

    def _sample(self, s):
        """Reparametrised action in (-1, 1)^m and its log density."""
        mu, log_std = self.actor(s).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 2)
        noise = self._randn(mu.shape)
        u = mu + log_std.exp() * noise
        log_p = (-0.5 * noise**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_p = log_p - 2 * (math.log(2) - u - F.softplus(-2 * u)).sum(-1)  # ln(1 - tanh(u)^2)
        return torch.tanh(u), log_p

    def _explore(self, s):
        with torch.no_grad():
            return self._sample(tensor(s)[None])[0][0].numpy()

    def _train(self, s, a, r, s2, live):
        temp = self.log_temp.exp().detach()
        with torch.no_grad():
            a2, log_p2 = self._sample(s2)
            soft = self._q(self.critics_target, s2, a2).min(0).values - temp * log_p2
            y = r + self.gamma * live * soft
        self._train_critics(s, a, y)
        a_new, log_p = self._sample(s)
        self._train_actor((temp * log_p - self._q(self.critics, s, a_new).min(0).values).mean())
        temp_loss = -(self.log_temp * (log_p.detach() + self.target_entropy)).mean()
        self.temp_opt.zero_grad()
        temp_loss.backward()
        self.temp_opt.step()
        polyak(self.critics_target, self.critics, self.tau)

    def act(self, obs):
        with torch.no_grad():
            mu = self.actor(tensor(self.encoder(obs))[None])[0, : self.m]
            return self._rescale(torch.tanh(mu).numpy())
