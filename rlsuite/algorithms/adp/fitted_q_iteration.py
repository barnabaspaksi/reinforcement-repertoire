"""Fitted Q-iteration: approximate value iteration on a batch.

Book:         Relates to S&B §16.5 and §11.3. Source: Gordon (1995); Ernst, Geurts & Wehenkel (2005).
Rule:         Repeat: y = r + gamma max_a Q_k(s', a); fit Q_{k+1} to the pairs ((s, a), y) by supervised regression.
Convergence:  For regressors that average (nearest neighbours, kernel smoothers, fixed trees) the iteration is a
              contraction. For least squares it may diverge: Tsitsiklis & Van Roy (1996) give a two-state example.
              With bounded error per fit eps and good coverage the loss is of order gamma eps/(1-gamma)^2 (Munos &
              Szepesvari, 2008).
Cost:         One regression per iteration; about 1/(1-gamma) iterations are needed.
Pitfalls:     The max over noisy fits overestimates. Actions absent from the data get invented values
              (extrapolation error), the central problem of offline RL (Levine et al., 2020).
Use when:     Off-policy batches together with a strong regressor.
Beyond S&B:   Bertsekas & Tsitsiklis (1996), Ch. 6, on approximate value iteration. Neural FQI (Riedmiller, 2005) plus
              replay and target networks is DQN.
"""

import numpy as np

from ...approach_utils.online import _discrete, resolve_features
from ...approach_utils.policies import argmax
from ...core.agent import BatchAgent
from ...core.registry import register


class RidgeRegressor:
    """Default regressor. Any object with fit(X, y) and predict(X) may take its place, e.g. from scikit-learn."""

    def __init__(self, ridge=1e-3):
        self.ridge = ridge

    def fit(self, X, y):
        if not hasattr(self, "_solve"):  # the inputs are the same in every iteration
            self._solve = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T)
        self.w = self._solve @ y
        return self

    def predict(self, X):
        return X @ self.w


@register("fitted_q_iteration", book="ext 16.5", kind="batch", needs=("features",),
          tags=("bertsekas", "off-policy", "control"))
class FittedQIteration(BatchAgent):
    """`regressor()` builds one regressor per action."""

    def __init__(self, features, n_actions, *, gamma=0.99, iterations=100, regressor=RidgeRegressor, seed=None):
        self.features, self.n_actions, self.gamma = features, n_actions, gamma
        self.iterations, self.regressor = iterations, regressor
        self.rng = np.random.default_rng(seed)
        self.models = []

    @classmethod
    def for_env(cls, env, *, features=None, **kwargs):
        return cls(resolve_features(features, env), _discrete(env.action_space, "action"), **kwargs)

    def _predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])

    def fit(self, data):
        X = np.array([self.features(t.obs) for t in data])
        X2 = np.array([self.features(t.next_obs) for t in data])
        a = np.array([int(t.action) for t in data])
        r = np.array([t.reward for t in data])
        live = np.array([not t.terminated for t in data], float)
        if len(np.unique(a)) < self.n_actions:
            raise ValueError("every action must occur in the batch")
        self.models, y = [self.regressor() for _ in range(self.n_actions)], r
        for _ in range(self.iterations):
            for b, model in enumerate(self.models):
                model.fit(X[a == b], y[a == b])
            y = r + self.gamma * live * self._predict(X2).max(1)
        return self

    def q(self, obs):
        return self._predict(self.features(obs)[None])[0]

    def act(self, obs):
        return argmax(self.q(obs), self.rng)
