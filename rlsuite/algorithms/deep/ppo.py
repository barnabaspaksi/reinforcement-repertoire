"""Proximal policy optimisation (PPO) with the clipped objective.

Book:         Extends S&B §13.5. Source: Schulman et al. (2017).
Rule:         With ratio q = pi(a|s)/pi_old(a|s), maximise E[min(q A, clip(q, 1-eps, 1+eps) A)] by several epochs of
              minibatch steps on the same batch.
Convergence:  The clip is a heuristic for the trust region of TRPO and does not bound the KL divergence; `target_kl`
              stops the epochs early as a safeguard. The KL-penalised form has convergence results (Liu et
              al., 2019).
Cost:         `epochs` passes per batch: several times more data efficient than A2C.
Pitfalls:     Performance depends strongly on implementation details such as advantage normalisation, orthogonal
              initialisation and learning-rate decay (Engstrom et al., 2020; Andrychowicz et al., 2021). It can
              collapse on tasks with sparse rewards or bounded Gaussian actions.
Use when:     Default on-policy method for discrete and continuous actions when simulation is affordable.
Beyond S&B:   Conservative policy iteration (Kakade & Langford, 2002) is the theoretical ancestor: small policy
              changes guarantee improvement. Bertsekas would call it approximate policy iteration with damping.
"""

import torch

from ...approach_utils.deep_policy import OnPolicyActorCritic
from ...core.registry import register


@register("ppo", book="ext 13.5", kind="control", needs=("torch",),
          tags=("deep", "policy-gradient", "actor-critic", "on-policy", "trust-region", "continuous-actions"))
class PPO(OnPolicyActorCritic):
    def __init__(self, *args, lr=3e-4, clip=0.2, epochs=10, minibatch=64, entropy_coef=0.0, value_coef=0.5,
                 target_kl=0.03, **kwargs):
        super().__init__(*args, **kwargs)
        self.clip, self.epochs, self.minibatch, self.target_kl = clip, epochs, minibatch, target_kl
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr, eps=1e-5)

    def _learn(self, batch):
        n = len(batch.s)
        for _ in range(self.epochs):
            for i in torch.randperm(n, generator=self.generator).split(self.minibatch):
                dist = self.actor(batch.s[i])
                log_ratio = dist.log_prob(batch.a[i]) - batch.log_p[i]
                ratio, adv = log_ratio.exp(), batch.advantage[i]
                surrogate = torch.min(ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv).mean()
                value_loss = (self.critic(batch.s[i])[:, 0] - batch.ret[i]).pow(2).mean()
                loss = -surrogate + self.value_coef * value_loss - self.entropy_coef * dist.entropy().mean()
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters, 0.5)
                self.optimizer.step()
            with torch.no_grad():
                log_ratio = self.actor(batch.s).log_prob(batch.a) - batch.log_p
                if self.target_kl and (log_ratio.exp() - 1 - log_ratio).mean() > self.target_kl:
                    break
