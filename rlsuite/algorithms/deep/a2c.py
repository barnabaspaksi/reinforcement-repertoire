"""Advantage actor-critic (A2C) with neural networks.

Book:         S&B §13.5 with n-step returns (§7.1) or truncated lambda-returns (§12.3).
Rule:         Ascend E[ln pi(a|s) Ahat] + entropy_coef * entropy, and regress v(s) on Ahat + v_old(s), one gradient
              step per batch of `n_steps` transitions.
Convergence:  To a neighbourhood of a stationary point under two-time-scale conditions, which common settings do not
              satisfy.
Cost:         One pass over each batch; data are used once.
Pitfalls:     Poor sample efficiency, sensitive to the learning rate: one large step can ruin the policy, and with it
              the next data. The factor gamma^t of the gradient is dropped, as in all deep implementations.
Use when:     Simulation is very cheap, or as the simple reference for PPO.
Beyond S&B:   Mnih et al. (2016) as A3C, with asynchronous actors that decorrelate the data. The entropy term is a
              heuristic against early determinism; soft actor-critic makes it part of the objective.
"""

import torch

from ...approach_utils.deep_policy import OnPolicyActorCritic
from ...core.registry import register


@register("a2c", book="ext 13.5", kind="control", needs=("torch",),
          tags=("deep", "policy-gradient", "actor-critic", "on-policy", "continuous-actions"))
class A2C(OnPolicyActorCritic):
    def __init__(self, *args, n_steps=32, lr=1e-3, entropy_coef=0.01, value_coef=0.5, **kwargs):
        super().__init__(*args, n_steps=n_steps, **kwargs)
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr)

    def _learn(self, batch):
        dist = self.actor(batch.s)
        policy_loss = -(dist.log_prob(batch.a) * batch.advantage).mean()
        value_loss = (self.critic(batch.s)[:, 0] - batch.ret).pow(2).mean()
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * dist.entropy().mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, 0.5)
        self.optimizer.step()
