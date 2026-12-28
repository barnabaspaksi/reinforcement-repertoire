"""Joins algorithms and tasks. This is the only module that knows both sides.

    from rlsuite import run
    result = run("sarsa", "windy_gridworld", episodes=300, alpha=0.5)
    result.history.returns, result.agent.Q
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import gymnasium as gym

from .approach_utils.features import default_features
from .approach_utils.policies import UniformPolicy
from .core import Agent, BatchAgent, History, Planner, collect, evaluate, get, train
from .tasks import TaskSpec, as_task


@dataclass
class Result:
    agent: Agent
    env: gym.Env
    history: History  # learning phase; empty for solvers and batch methods
    evaluation: History | None  # frozen policy, if eval_episodes > 0


def _parameters(cls) -> set[str]:
    """Names accepted by the constructors along the inheritance chain, as far as **kwargs pass them on."""
    found: set[str] = set()
    for base in cls.__mro__:
        init = base.__dict__.get("__init__")
        if init is None or base is object:
            continue
        params = inspect.signature(init).parameters.values()
        found |= {p.name for p in params}
        if not any(p.kind is p.VAR_KEYWORD for p in params):
            break
    return found


def build(algorithm: str, task: str | TaskSpec | gym.Env, *, seed: int | None = None,
          task_kwargs: dict | None = None, **hyper) -> tuple[Agent, gym.Env]:
    """Create the environment and the agent, filling in what the task knows and `hyper` does not override:
    gamma, features, target and behaviour policies, and the task's hints."""
    spec, task = get(algorithm), as_task(task)
    env = task.build(tabular="discrete" in spec.needs, **(task_kwargs or {}))
    accepted = _parameters(spec.cls)
    defaults = dict(task.hints)
    if spec.kind != "bandit":  # a bandit's gamma is a preference of the agent, not part of the task
        defaults["gamma"] = task.gamma
    if "features" in spec.needs and "features" not in hyper:
        defaults["features"] = (task.features or default_features)(env)
    if "policy" in spec.needs:
        defaults["policy"] = task.policy(env) if task.policy else UniformPolicy(int(env.action_space.n))
        if "off-policy" in spec.tags and task.behavior:
            defaults["behavior"] = task.behavior(env)
    if "simulator" in spec.needs and task.policy:
        defaults["base"] = task.policy(env)
    model_based = spec.kind == "solver" or "model" in spec.needs
    kwargs = {k: v for k, v in defaults.items() if k in accepted or (k == "gamma" and model_based)}
    unknown = set(hyper) - accepted - {"gamma"}
    if unknown:
        raise TypeError(f"{algorithm} does not accept {sorted(unknown)}; "
                        f"options: {sorted(accepted - {'self', 'args', 'kwargs'})}")
    return spec.cls.for_env(env, seed=seed, **{**kwargs, **hyper}), env


def run(algorithm: str, task: str | TaskSpec | gym.Env, *, episodes: int | None = None, steps: int | None = None,
        eval_episodes: int = 0, eval_steps: int = 10_000, seed: int | None = 0, keep_rewards: bool | None = None,
        batch_policy=None, data=None, task_kwargs: dict | None = None, callback=None, **hyper) -> Result:
    """Build, then learn, solve or fit, depending on the kind of algorithm.

    Learners use `episodes` and/or `steps`. Batch methods collect `steps` transitions with `batch_policy`, uniformly
    random by default, unless logged transitions are passed as `data`. Solvers need neither. `eval_episodes` > 0 adds
    an evaluation of the resulting policy: one run of `eval_steps` for continuing tasks, none for bandits, where a
    reset would draw a new problem.
    """
    task = as_task(task)
    agent, env = build(algorithm, task, seed=seed, task_kwargs=task_kwargs, **hyper)
    keep = task.continuing if keep_rewards is None else keep_rewards
    history = History()
    if isinstance(agent, Planner):
        agent.solve()
    elif isinstance(agent, BatchAgent):
        policy = batch_policy or UniformPolicy(int(env.action_space.n))
        agent.fit(data if data is not None else collect(env, policy, steps=steps or 10_000, seed=seed))
    else:
        if episodes is None and steps is None:
            episodes, steps = (None, 10_000) if task.continuing else (500, None)
        history = train(env, agent, episodes=episodes, steps=steps, seed=seed, keep_rewards=keep, callback=callback)
    evaluation = None
    if eval_episodes and get(algorithm).kind != "bandit":
        evaluation = evaluate(env, agent, episodes=1 if task.continuing else eval_episodes, max_steps=eval_steps,
                              seed=None if seed is None else seed + 1, keep_rewards=keep)
    return Result(agent, env, history, evaluation)
