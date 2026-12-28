"""Differentiable policies with linear parameters, for policy-gradient methods (S&B §13.1, §13.7).

`theta` is one matrix, and `grad_log(x, a)` returns grad_theta ln pi(a | x, theta) with the same shape.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .features import FeatureMap
from .online import OnlineAgent, resolve_features
from .policies import sample, softmax


class SoftmaxPolicy:
    """Softmax in action preferences h(s, a) = theta_a'x(s) (eq. 13.2); score as in eq. 13.9.

    It can represent stochastic optima, but it approaches a deterministic policy only as preferences diverge.
    Near such corners the gradient vanishes, which is the usual reason for plateaus.
    """

    def __init__(self, features: FeatureMap, n_actions: int):
        self.theta = np.zeros((n_actions, features.n))
        self.n_actions = n_actions

    def probs(self, x):
        return softmax(self.theta @ x)

    def sample(self, x, rng):
        return sample(self.probs(x), rng)

    def mode(self, x):
        return int(np.argmax(self.theta @ x))

    def grad_log(self, x, a):
        score = -self.probs(x)
        score[a] += 1.0
        return np.outer(score, x)


class GaussianPolicy:
    """Independent normals with mu = theta_mu'x and sigma = exp(theta_sigma'x) (eqs. 13.19 to 13.21).

    The score grows like 1/sigma, so updates explode as the policy becomes deterministic. `min_sigma` bounds
    this. Samples are not clipped here: the score must be taken at the sampled action, so any clipping belongs
    to the environment side.
    """

    def __init__(self, features: FeatureMap, action_dim: int, *, sigma0: float = 1.0, min_sigma: float = 0.05):
        self.theta = np.zeros((2 * action_dim, features.n))
        self.m, self.log_sigma0, self.min_sigma = action_dim, np.log(sigma0), min_sigma

    def moments(self, x):
        out = self.theta @ x
        return out[: self.m], np.maximum(np.exp(np.clip(out[self.m:] + self.log_sigma0, -20, 5)), self.min_sigma)

    def sample(self, x, rng):
        mu, sigma = self.moments(x)
        return mu + sigma * rng.standard_normal(self.m)

    def mode(self, x):
        return self.moments(x)[0]

    def grad_log(self, x, a):
        mu, sigma = self.moments(x)
        z = (np.asarray(a, float) - mu) / sigma
        return np.outer(np.concatenate([z / sigma, z**2 - 1.0]), x)


def make_policy(space: gym.Space, features: FeatureMap, **kwargs):
    if isinstance(space, gym.spaces.Discrete):
        return SoftmaxPolicy(features, int(space.n), **kwargs)
    if isinstance(space, gym.spaces.Box) and len(space.shape) == 1:
        return GaussianPolicy(features, space.shape[0], **kwargs)
    raise ValueError(f"no linear policy for action space {space}")


class PolicyGradientAgent(OnlineAgent):
    """Common parts of the linear policy-gradient methods: the actor `pi`, the critic v(s, w) = w'x_c(s).

    A state is encoded as the pair (x, x_c) of actor and critic features, equal unless `critic_features` is
    given. `act` samples from the policy, because the optimum may be stochastic (S&B Example 13.1); set
    `deterministic=True` to use its mode.
    """

    def __init__(self, features: FeatureMap, action_space: gym.Space, *, critic_features: FeatureMap | None = None,
                 gamma: float = 1.0, alpha_theta: float = 0.01, alpha_w: float = 0.1, theta0=None,
                 deterministic: bool = False, policy_kwargs: dict | None = None, seed: int | None = None):
        super().__init__(gamma=gamma, seed=seed)
        self.features, self.critic_features = features, critic_features or features
        self.pi = make_policy(action_space, features, **(policy_kwargs or {}))
        if theta0 is not None:
            self.pi.theta = np.array(theta0, float).reshape(self.pi.theta.shape)
        self.w = np.zeros(self.critic_features.n)
        self.alpha_theta, self.alpha_w, self.deterministic = alpha_theta, alpha_w, deterministic

    @classmethod
    def for_env(cls, env, *, features=None, critic_features=None, **kwargs):
        if critic_features is not None:
            critic_features = resolve_features(critic_features, env)
        return cls(resolve_features(features, env), env.action_space, critic_features=critic_features, **kwargs)

    def _encode(self, obs):
        x = self.features(obs)
        return x, x if self.critic_features is self.features else self.critic_features(obs)

    def _terminal(self, obs):
        return np.zeros(self.features.n), np.zeros(self.critic_features.n)

    def _select(self, s, obs):
        return self.pi.sample(s[0], self.rng)

    def act(self, obs):
        x = self.features(obs)
        return self.pi.mode(x) if self.deterministic else self.pi.sample(x, self.rng)

    def value(self, obs) -> float:
        return float(self.w @ self.critic_features(obs))
