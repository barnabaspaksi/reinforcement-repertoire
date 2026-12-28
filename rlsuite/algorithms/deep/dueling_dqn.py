"""Dueling network architecture.

Book:         Extends S&B §16.5; the advantage function appears in Ch. 13.
Rule:         Q(s,a) = V(s) + A(s,a) - mean_a' A(s,a'), with V and A as two heads of one network. Trained with the
              double DQN target.
Convergence:  As DQN. The subtraction only makes V and A identifiable.
Cost:         As DQN, with a slightly larger network.
Pitfalls:     The benefit shows with many actions of similar value; with two actions there is hardly any.
Use when:     In many states the choice of the action does not matter, so V can be learned from every action.
Beyond S&B:   Wang et al. (2016). Baird (1993) introduced advantage updating for the same reason: differences
              between actions are small compared with the values themselves.
"""

import torch
from torch import nn

from ...approach_utils.nets import mlp
from ...core.registry import register
from .double_dqn import DoubleDQN


class DuelingNet(nn.Module):
    def __init__(self, n_in, hidden, n_actions):
        super().__init__()
        self.body = nn.Sequential(mlp([n_in, *hidden]), nn.ReLU())
        self.value, self.advantage = nn.Linear(hidden[-1], 1), nn.Linear(hidden[-1], n_actions)

    def forward(self, s) -> torch.Tensor:
        h = self.body(s)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(1, keepdim=True)


@register("dueling_dqn", book="ext 16.5", kind="control", needs=("torch",), tags=("deep", "off-policy", "replay"))
class DuelingDQN(DoubleDQN):
    def _make_net(self):
        return DuelingNet(self.encoder.n, self.hidden, self.n_actions)
