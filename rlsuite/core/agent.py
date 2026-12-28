"""Agent contracts.

The interaction protocol is the start / step / end interface of RL-Glue (Tanner & White, 2009), which
matches the time indexing of the pseudocode in Sutton & Barto: A_t is chosen in S_t, and R_{t+1}, S_{t+1}
arrive together. Three roles share it, so any of them can be run by `core.runner`:

    Agent       learns online from the stream of experience.
    Planner     is given a model (`TabularMDP`), computes in `solve()`, then acts.
    BatchAgent  is given a fixed list of transitions, computes in `fit()`, then acts.

`end(..., terminated=False)` signals truncation (a time limit or an exhausted step budget). The final state
then still has value and learners must bootstrap from it. Treating a time limit as termination silently
changes the MDP being solved (Pardo et al., 2018).
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from .mdp import TabularMDP
    from .registry import AlgorithmSpec
    from .runner import Transition


def agent_rng(seed: int | None, stream: int = 1) -> np.random.Generator:
    """Random stream of an agent, distinct from `np.random.default_rng(seed)`, which Gymnasium uses.

    With identical streams the agent's action and the environment's next transition would be drawn from the same
    numbers whenever both got the same seed. The two would be correlated and the simulated MDP would be a
    different one, without any visible error. `stream` separates several generators within one agent, for
    example the policy and the internal simulator of a planner.
    """
    return np.random.default_rng() if seed is None else np.random.default_rng([seed, 0xA6E27, stream])


class Agent(ABC):
    """An online decision maker. `obs` is whatever the agent treats as its state (S&B §17.3)."""

    spec: ClassVar[AlgorithmSpec]

    @classmethod
    def for_env(cls, env: gym.Env, **kwargs) -> Agent:
        """Build an agent, reading sizes and the model from `env`. Families override this."""
        return cls(**kwargs)

    @abstractmethod
    def start(self, obs) -> Any:
        """First observation of an episode; returns the first action."""

    @abstractmethod
    def step(self, reward: float, obs) -> Any:
        """Reward and next observation for the previous action; returns the next action."""

    @abstractmethod
    def end(self, reward: float, obs, terminated: bool) -> None:
        """Final reward and observation. `terminated=False` means truncated: bootstrap from `obs`."""

    @abstractmethod
    def act(self, obs) -> Any:
        """Action of the learned policy, without learning or deliberate exploration."""

    def reset(self) -> None:  # noqa: B027  (optional hook)
        """Forget what `act` remembers within an episode; called before each evaluation episode.

        Most agents are memoryless and need nothing here. Agents that commit to an option, or that carry a
        belief or a recurrent state, clear it.
        """

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> Agent:
        """Unpickle an agent. Only load files you trust: unpickling can execute code."""
        return pickle.loads(Path(path).read_bytes())


@dataclass
class Solution:
    """Output of a solver. `residuals` traces the quantity named by the solver, normally the sup-norm change."""

    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray  # (S, A) action probabilities
    iterations: int
    residuals: list[float] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


class ActingAgent(Agent):
    """Base for agents that only act during interaction; whatever they compute happens elsewhere or in `act`."""

    def start(self, obs):
        return self.act(obs)

    def step(self, reward, obs):
        return self.act(obs)

    def end(self, reward, obs, terminated):
        pass


class Planner(ActingAgent):
    """Computes a `Solution` from a known model. States must be the integers of the model."""

    def __init__(self, mdp: TabularMDP, *, seed: int | None = None):
        self.mdp = mdp
        self.rng = agent_rng(seed)
        self.solution: Solution | None = None

    @classmethod
    def for_env(cls, env, **kwargs):
        from .mdp import mdp_from_env

        gamma = kwargs.pop("gamma", None)
        return cls(mdp_from_env(env, gamma), **kwargs)

    @abstractmethod
    def _solve(self) -> Solution: ...

    def solve(self) -> Solution:
        self.solution = self._solve()
        return self.solution

    def act(self, obs):
        if self.solution is None:
            self.solve()
        return int(self.rng.choice(self.mdp.n_actions, p=self.solution.policy[int(obs)]))


class BatchAgent(ActingAgent):
    """Learns from a fixed data set of `Transition`s."""

    @abstractmethod
    def fit(self, data: list[Transition]) -> BatchAgent: ...
