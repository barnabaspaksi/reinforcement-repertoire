"""The interaction loop. It knows the Gymnasium API and the Agent contract, and nothing else."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np

from .agent import Agent, agent_rng


class Transition(NamedTuple):
    obs: Any
    action: Any
    reward: float
    next_obs: Any
    terminated: bool
    truncated: bool
    behavior_prob: float = 1.0


@dataclass
class History:
    """Undiscounted return and length of each episode, plus every reward when `keep_rewards` is set."""

    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

    def mean_return(self, last: int | None = None) -> float:
        window = self.returns[-last:] if last else self.returns
        return float(np.mean(window)) if window else float("nan")

    def reward_rate(self, last: int | None = None) -> float:
        """Average reward per step, the objective of the continuing setting (S&B §10.3)."""
        window = self.rewards[-last:] if last else self.rewards
        return float(np.mean(window)) if window else float("nan")


def train(env: gym.Env, agent: Agent, *, episodes: int | None = None, steps: int | None = None,
          seed: int | None = None, keep_rewards: bool = False,
          callback: Callable[[int, Agent, History], bool | None] | None = None) -> History:
    """Run `agent` in `env` until `episodes` or `steps` is reached, whichever comes first.

    An exhausted step budget is reported to the agent as truncation, never as termination.
    `callback(episode, agent, history)` runs after each episode; returning True stops training.
    """
    if episodes is None and steps is None:
        raise ValueError("give episodes, steps, or both")
    history, total = History(), 0
    while (episodes is None or len(history.returns) < episodes) and (steps is None or total < steps):
        obs, _ = env.reset(seed=seed)
        seed = None  # later resets continue the environment's own random stream
        action, ret, length = agent.start(obs), 0.0, 0
        while True:
            obs, reward, terminated, truncated, _ = env.step(action)
            reward = float(reward)
            ret, length, total = ret + reward, length + 1, total + 1
            if keep_rewards:
                history.rewards.append(reward)
            if terminated or truncated or (steps is not None and total >= steps):
                agent.end(reward, obs, bool(terminated))
                break
            action = agent.step(reward, obs)
        history.returns.append(ret)
        history.lengths.append(length)
        if callback is not None and callback(len(history.returns), agent, history):
            break
    return history


def evaluate(env: gym.Env, agent: Agent, *, episodes: int = 20, max_steps: int = 10_000,
             seed: int | None = None, keep_rewards: bool = False) -> History:
    """Run `agent.act` without learning. `max_steps` guards against policies that never terminate."""
    history = History()
    for _ in range(episodes):
        obs, _ = env.reset(seed=seed)
        agent.reset()
        seed, ret, length = None, 0.0, 0
        for _ in range(max_steps):
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            ret, length = ret + float(reward), length + 1
            if keep_rewards:
                history.rewards.append(float(reward))
            if terminated or truncated:
                break
        history.returns.append(ret)
        history.lengths.append(length)
    return history


def collect(env: gym.Env, policy, *, steps: int, seed: int | None = None) -> list[Transition]:
    """Gather a batch with `policy` (anything with `probs(obs)`), recording behaviour probabilities."""
    rng = agent_rng(seed)
    data: list[Transition] = []
    obs, _ = env.reset(seed=seed)
    while len(data) < steps:
        p = policy.probs(obs)
        action = int(rng.choice(len(p), p=p))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        data.append(Transition(obs, action, float(reward), next_obs, bool(terminated), bool(truncated),
                               float(p[action])))
        obs = env.reset()[0] if terminated or truncated else next_obs
    return data
