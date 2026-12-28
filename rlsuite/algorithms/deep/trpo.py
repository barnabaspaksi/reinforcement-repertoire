"""Trust-region policy optimisation (TRPO).

Book:         Extends S&B §13.5; natural gradients are mentioned in the notes to Ch. 13. Source: Schulman et al. (2015).
Rule:         Maximise E[pi/pi_old A] subject to E[KL(pi_old || pi)] <= max_kl: direction F^-1 g by conjugate gradients
              with Fisher-vector products, step length from the constraint, then a backtracking line search.
Convergence:  The theory gives monotone improvement for a penalised bound (after Kakade & Langford, 2002); the
              practical algorithm replaces the maximal KL by its mean and loses the strict guarantee.
Cost:         About `cg_steps` extra backward passes per update; one policy step per batch.
Pitfalls:     Does not combine well with parameters shared by actor and critic, or with noise such as dropout.
              Large batches are needed for a usable Fisher estimate.
Use when:     Stable, nearly monotone progress matters more than speed, or natural gradients are the object of study.
Beyond S&B:   Without the line search it is the natural policy gradient (Kakade, 2002). In the tabular softmax case
              this is mirror descent, with global convergence (Agarwal et al., 2021).
"""

import torch
from torch.distributions import kl_divergence
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from ...approach_utils.deep_policy import OnPolicyActorCritic
from ...core.registry import register


def conjugate_gradient(matvec, b, steps, tol=1e-10):
    x, r = torch.zeros_like(b), b.clone()
    p, rr = r.clone(), r @ r
    for _ in range(steps):
        Ap = matvec(p)
        alpha = rr / (p @ Ap)
        x, r = x + alpha * p, r - alpha * Ap
        new = r @ r
        if new < tol:
            break
        p, rr = r + new / rr * p, new
    return x


@register("trpo", book="ext 13.5", kind="control", needs=("torch",),
          tags=("deep", "policy-gradient", "natural-gradient", "actor-critic", "on-policy", "trust-region",
                "continuous-actions"))
class TRPO(OnPolicyActorCritic):
    def __init__(self, *args, max_kl=0.01, cg_steps=10, damping=0.1, backtracks=10, critic_lr=1e-3,
                 critic_epochs=10, minibatch=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_kl, self.cg_steps, self.damping, self.backtracks = max_kl, cg_steps, damping, backtracks
        self.critic_epochs, self.minibatch = critic_epochs, minibatch
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    def _learn(self, batch):
        params = list(self.actor.parameters())
        flat = lambda grads: torch.cat([g.reshape(-1) for g in grads])

        def surrogate():
            return ((self.actor(batch.s).log_prob(batch.a) - batch.log_p).exp() * batch.advantage).mean()

        with torch.no_grad():
            old_dist = self.actor(batch.s)
        kl = lambda: kl_divergence(old_dist, self.actor(batch.s)).mean()
        old_value = surrogate()
        g = flat(torch.autograd.grad(old_value, params)).detach()
        grad_kl = flat(torch.autograd.grad(kl(), params, create_graph=True))

        def fisher(v):
            return flat(torch.autograd.grad(grad_kl @ v, params, retain_graph=True)).detach() + self.damping * v

        direction = conjugate_gradient(fisher, g, self.cg_steps)
        curvature = direction @ fisher(direction)
        if g.norm() > 1e-10 and curvature > 0:
            step = torch.sqrt(2 * self.max_kl / curvature) * direction
            theta = parameters_to_vector(params).detach()
            with torch.no_grad():
                for i in range(self.backtracks):
                    vector_to_parameters(theta + 0.5**i * step, params)
                    if surrogate() > old_value and kl() <= self.max_kl:
                        break
                else:
                    vector_to_parameters(theta, params)

        for _ in range(self.critic_epochs):
            for i in torch.randperm(len(batch.s), generator=self.generator).split(self.minibatch):
                loss = (self.critic(batch.s[i])[:, 0] - batch.ret[i]).pow(2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
