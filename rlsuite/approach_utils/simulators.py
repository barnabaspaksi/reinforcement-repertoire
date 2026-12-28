"""Generative models for planning at decision time.

A simulator has `root(obs)`, which returns a fresh copy of the current state, and `step(state, a)`, which
returns (state, obs, reward, done) and may modify `state`.
"""

from __future__ import annotations

import copy

import numpy as np

from ..core.mdp import TabularMDP


class MDPSimulator:
    """Samples from a `TabularMDP`; the state is the observation itself."""

    def __init__(self, mdp: TabularMDP, rng: np.random.Generator):
        self.mdp, self.rng, self.n_actions = mdp, rng, mdp.n_actions

    def root(self, obs):
        return int(obs)

    def step(self, state, a):
        s2, r, done = self.mdp.sample(state, a, self.rng)
        return s2, s2, r, done


class EnvSimulator:
    """Uses deep copies of a live Gymnasium environment, whatever its state space.

    Each copy gets its own random stream. Without that, every copy would replay the environment's actual
    future noise and the planner would be clairvoyant. The planner must act in the very `env` given here.
    Time limits of the wrappers count as the end of the episode, as they do in the real run.
    """

    def __init__(self, env, rng: np.random.Generator):
        self.env, self.rng, self.n_actions = env, rng, int(env.action_space.n)

    def root(self, obs):
        clone = copy.deepcopy(self.env)
        clone.unwrapped.np_random = np.random.default_rng(self.rng.integers(2**63))
        return clone

    def step(self, state, a):
        obs, r, terminated, truncated, _ = state.step(a)
        return state, obs, float(r), terminated or truncated


def make_simulator(env, rng: np.random.Generator):
    """The tabular model when the environment has one, otherwise copies of the environment."""
    base = env.unwrapped
    if isinstance(getattr(base, "mdp", None), TabularMDP) and env.observation_space == base.observation_space:
        return MDPSimulator(base.mdp, rng)
    return EnvSimulator(env, rng)
