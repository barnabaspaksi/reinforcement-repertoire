"""Residual gradient with double sampling: SGD on the mean squared Bellman error.

Book:         S&B §11.5 (second part) and §11.6 (the Bellman error is not learnable).
Rule:         w <- w + alpha [rho delta] [x - gamma rho~ x~'], where (rho~, x~') comes from a second, independent
              transition out of the same state. The product of independent samples is unbiased for the
              product of expectations.
Convergence:  To the minimum of BE(w) = ||v_w - T_pi v_w||^2_mu, for any distribution mu and linear v; to a local
              minimum for nonlinear v (Baird, 1995).
Cost:         O(d) per step plus one extra sample from a model.
Pitfalls:     Needs a simulator that can be reset to S. Slow, because the matrix is (I - gamma P)'D(I - gamma P)
              in effect, i.e. the condition number is squared. The minimum of BE can be a poor value function
              (A-presplit example) and cannot be determined from ordinary trajectories at all.
Use when:     Simulators with cheap resets, if stability matters more than speed.
Beyond S&B:   Scherrer (2010) compares BE and PBE minimisation: ||v_w - v_pi|| <= BE / (1-gamma) holds for BE
              only, but the TD solution is often better in practice. SBEED (Dai et al., 2018) avoids double
              sampling by a saddle-point formulation.
"""

from ...approach_utils.online import LinearPrediction
from ...approach_utils.policies import sample
from ...core.mdp import mdp_from_env
from ...core.registry import register


@register("residual_gradient", book="11.5", kind="prediction", needs=("features", "policy", "model"),
          tags=("gradient", "linear", "off-policy"))
class ResidualGradient(LinearPrediction):
    """`resample(s, a) -> (s', r, terminated)` draws the second transition; from the tabular model by default."""

    def __init__(self, features, policy, behavior=None, *, resample=None, **kwargs):
        super().__init__(features, policy, behavior, **kwargs)
        self.resample = resample

    @classmethod
    def for_env(cls, env, *, resample=None, **kwargs):
        agent = super().for_env(env, **kwargs)
        if resample is None:
            mdp = mdp_from_env(env)
            resample = lambda s, a: mdp.sample(int(s), a, agent.rng)
        agent.resample = resample
        return agent

    def _select(self, x, obs):
        self._obs = obs
        return super()._select(x, obs)

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        b = self.behavior.probs(self._obs)
        a_ = sample(b, self.rng)
        s_, _, end = self.resample(self._obs, a_)
        rho_ = self.policy.probs(self._obs)[a_] / b[a_]
        x_ = self._terminal(s_) if end else self.features(s_)
        self.w += self.alpha * self.rho * delta * (x - self.gamma * rho_ * x_)
