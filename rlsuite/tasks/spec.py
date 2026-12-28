"""Task registry.

A task is a function that returns a Gymnasium environment, plus what algorithms may want to know about it:
the discount, a feature map, a finite view, policies to evaluate. Register one like this:

    @register_task("my_task", gamma=0.99, features=lambda env: Fourier(LOW, HIGH, order=3))
    def my_task(size=5):
        return MyEnv(size)

Everything except the name is optional. A task without features gets the default of approach_utils/features.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym


@dataclass(frozen=True)
class TaskSpec:
    """name, make   registry key and environment factory
    gamma           discount that belongs to the problem statement
    book            S&B example, or the source of the task
    max_steps       time limit; reaching it is truncation, not termination
    continuing      no episodes: runs are measured in steps and by reward rate
    features        env -> feature map
    tabular         env -> env with Discrete observations, for tabular methods on continuous tasks
    policy          env -> target policy for prediction problems
    behavior        env -> behaviour policy for off-policy prediction
    hints           default hyperparameters by argument name, applied if the algorithm needs that argument
    """

    name: str
    make: Callable[..., gym.Env] = field(repr=False)
    gamma: float = 1.0
    book: str = ""
    max_steps: int | None = None
    continuing: bool = False
    features: Callable | None = field(default=None, repr=False)
    tabular: Callable | None = field(default=None, repr=False)
    policy: Callable | None = field(default=None, repr=False)
    behavior: Callable | None = field(default=None, repr=False)
    hints: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def summary(self) -> str:
        return (self.make.__doc__ or "").strip().split("\n")[0]

    def build(self, *, tabular: bool = False, **kwargs) -> gym.Env:
        env = self.make(**kwargs)
        if self.max_steps is not None:
            env = gym.wrappers.TimeLimit(env, self.max_steps)
        if tabular and not isinstance(env.observation_space, gym.spaces.Discrete):
            if self.tabular is None:
                raise ValueError(f"task {self.name!r} has no finite view, but this algorithm needs Discrete "
                                 "observations; "
                                 "wrap the environment, e.g. with rlsuite.tasks.task_utils.Binning")
            env = self.tabular(env)
        return env


_TASKS: dict[str, TaskSpec] = {}


def register_task(name: str, **fields) -> Callable:
    def wrap(make: Callable[..., gym.Env]) -> Callable[..., gym.Env]:
        if name in _TASKS and _TASKS[name].make.__qualname__ != make.__qualname__:
            raise ValueError(f"task {name!r} is already registered")
        _TASKS[name] = TaskSpec(name, make, **fields)
        return make

    return wrap


def get_task(name: str) -> TaskSpec:
    if name not in _TASKS:
        import difflib

        close = difflib.get_close_matches(name, _TASKS, n=3)
        raise KeyError(f"unknown task {name!r}." + (f" Did you mean {', '.join(close)}?" if close else ""))
    return _TASKS[name]


def tasks() -> list[TaskSpec]:
    return sorted(_TASKS.values(), key=lambda t: t.name)


def as_task(task: str | TaskSpec | gym.Env) -> TaskSpec:
    """Accept a registered name, a spec, a Gymnasium id such as "CartPole-v1", or an environment instance."""
    if isinstance(task, TaskSpec):
        return task
    if isinstance(task, gym.Env):
        return TaskSpec(str(task), lambda: task)
    if task in _TASKS or task not in gym.registry:
        return get_task(task)
    return TaskSpec(task, lambda **kw: gym.make(task, **kw), gamma=0.99)
