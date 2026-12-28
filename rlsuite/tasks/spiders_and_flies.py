"""Spiders and flies (after Bertsekas, 2020): a cooperative task with a product action space."""

import gymnasium as gym
import numpy as np

from ..approach_utils.policies import FunctionPolicy
from .gridworlds import MOVES
from .spec import register_task

STEPS = np.array(((0, 0), *MOVES))


class SpidersAndFlies(gym.Env):
    """Spiders on a grid catch resting flies. Each spider stays or moves to a neighbouring cell at every step; the
    joint action is the row-major index of `action_components`. Reward -1 per step until all flies are caught.
    """

    def __init__(self, size=8, spiders=2, flies=3):
        self.size, self.n_spiders, self.n_flies = size, spiders, flies
        self.action_components = (len(STEPS),) * spiders
        self.action_space = gym.spaces.Discrete(len(STEPS) ** spiders)
        self.observation_space = gym.spaces.MultiDiscrete([size] * (2 * spiders + 2 * flies) + [2] * flies)

    def _obs(self):
        return np.concatenate([self.spiders.ravel(), self.flies.ravel(), self.alive.astype(int)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.spiders = np.zeros((self.n_spiders, 2), int)
        cells = 1 + self.np_random.choice(self.size**2 - 1, self.n_flies, replace=False)
        self.flies = np.column_stack(np.divmod(cells, self.size))
        self.alive = np.ones(self.n_flies, bool)
        return self._obs(), {}

    def step(self, action):
        moves = STEPS[list(np.unravel_index(int(action), self.action_components))]
        self.spiders = np.clip(self.spiders + moves, 0, self.size - 1)
        self.alive &= ~(self.flies[:, None] == self.spiders[None]).all(2).any(1)
        return self._obs(), -1.0, not self.alive.any(), False, {}


def nearest_fly_policy(env) -> FunctionPolicy:
    """Base heuristic: each spider walks to its nearest living fly, ignoring the others."""
    base = env.unwrapped
    m, k = base.n_spiders, base.n_flies

    def probs(obs):
        obs = np.asarray(obs)
        spiders, flies = obs[: 2 * m].reshape(m, 2), obs[2 * m : 2 * (m + k)].reshape(k, 2)[obs[2 * (m + k):] == 1]
        choice = []
        for s in spiders:
            gap = flies[np.abs(flies - s).sum(1).argmin()] - s
            distance = np.abs(gap - STEPS).sum(1)
            choice.append(int(distance.argmin()))
        p = np.zeros(base.action_space.n)
        p[np.ravel_multi_index(choice, base.action_components)] = 1.0
        return p

    return FunctionPolicy(probs)


@register_task("spiders_and_flies", gamma=1.0, book="Bertsekas (2020)", max_steps=200,
               policy=nearest_fly_policy)
def spiders_and_flies(size=8, spiders=2, flies=3):
    """Two spiders cooperate to catch three flies in as few steps as possible."""
    return SpidersAndFlies(size, spiders, flies)
