"""Quantile-regression DQN: distributional reinforcement learning.

Book:         Not in S&B; it replaces the expected return of Ch. 3 by its distribution. Source: Dabney et al. (2018).
Rule:         The network outputs N quantiles theta_i(s,a) of the return. Targets r + gamma theta_j(s', a*; w-), with a*
              greedy for the mean, are fitted by the quantile Huber loss at tau_i = (i - 1/2)/N.
Convergence:  For evaluation, the projected distributional Bellman operator contracts in the infinity-Wasserstein
              metric. The control operator is not a contraction in any metric, although the means converge
              (Bellemare et al., 2017).
Cost:         O(N^2) per sample for the loss, N times the outputs.
Pitfalls:     Quantiles may cross. In the tabular and linear cases there is no gain in expected performance; the
              benefit comes with nonlinear networks, probably as a better auxiliary task (Lyle et al., 2019).
Use when:     Risk-sensitive decisions (e.g. CVaR from the lower quantiles), or simply as a stronger DQN.
Beyond S&B:   Bellemare, Dabney & Rowland (2023), the textbook of the field. Dabney et al. (2020) report
              distributional codes in dopamine neurons, linking to S&B Ch. 15.
"""

import torch
from torch.nn import functional as F

from ...approach_utils.nets import mlp, tensor
from ...core.registry import register
from .dqn import DQN


@register("qr_dqn", book="ext 16.5", kind="control", needs=("torch",),
          tags=("deep", "off-policy", "replay", "distributional", "risk"))
class QRDQN(DQN):
    def __init__(self, *args, n_quantiles=32, **kwargs):
        self.n_quantiles = n_quantiles
        super().__init__(*args, **kwargs)

    def _make_net(self):
        return mlp([self.encoder.n, *self.hidden, self.n_actions * self.n_quantiles])

    def quantiles(self, net, s) -> torch.Tensor:
        return net(s).view(len(s), self.n_actions, self.n_quantiles)

    def _values(self, net, s):
        return self.quantiles(net, s).mean(2)

    def _loss(self, batch):
        rows = torch.arange(len(batch.r))
        with torch.no_grad():
            nxt = self.quantiles(self.target_net, tensor(batch.s2))
            nxt = nxt[rows, nxt.mean(2).argmax(1)]
            y = tensor(batch.r)[:, None] + self.gamma * tensor(batch.live)[:, None] * nxt
        theta = self.quantiles(self.net, tensor(batch.s))[rows, torch.as_tensor(batch.a)]
        u = y[:, None, :] - theta[:, :, None]  # (batch, quantile i, target j)
        tau = (torch.arange(self.n_quantiles) + 0.5) / self.n_quantiles
        huber = F.huber_loss(u, torch.zeros_like(u), reduction="none")
        loss = ((tau[None, :, None] - (u.detach() < 0).float()).abs() * huber).mean(2).sum(1)
        return loss, (y.mean(1) - theta.mean(1)).detach()
