"""Architecture rules, documentation of every algorithm, and basic health of every task."""

import ast
import pathlib
import pickle

import gymnasium as gym
import numpy as np
import pytest

import rlsuite
from rlsuite import PRESETS, build, specs, tasks
from rlsuite.core import train
from rlsuite.tasks.gridworlds import maze_mdp

ROOT = pathlib.Path(rlsuite.__file__).parent
SECTIONS = ("Book:", "Rule:", "Convergence:", "Cost:", "Pitfalls:", "Use when:", "Beyond S&B:")


def _imported_packages(path):
    """Top-level parts of rlsuite that a module imports, with relative imports resolved."""
    package = path.relative_to(ROOT).parts[:-1]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level:
            full = [*package[: len(package) - node.level + 1], *(node.module or "").split(".")]
            yield from [full[0]] if full[0] else [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rlsuite."):
            yield node.module.split(".")[1]


@pytest.mark.parametrize("package, forbidden", [
    ("core", {"approach_utils", "tasks", "experiment", "presets", "cli"}),
    ("approach_utils", {"algorithms", "tasks", "experiment", "presets", "cli"}),
    ("algorithms", {"tasks", "experiment", "presets", "cli"}),
    ("tasks", {"algorithms", "experiment", "presets", "cli"}),
])
def test_layers_do_not_mix(package, forbidden):
    for path in (ROOT / package).rglob("*.py"):
        assert not forbidden & set(_imported_packages(path)), path


@pytest.mark.parametrize("spec", specs(), ids=lambda s: s.name)
def test_theory_docstring_is_complete(spec):
    positions = [spec.doc.find("\n" + s) for s in SECTIONS]
    assert -1 not in positions and positions == sorted(positions), f"{spec.cls.__module__} lacks sections"
    assert "S&B" in spec.doc or "§" in spec.doc


def test_chapter_map_is_current():
    from rlsuite.cli import CHAPTERS, book_map

    assert {s.book.removeprefix("ext ").split(".")[0] for s in specs()} == set(CHAPTERS)
    assert (ROOT.parent / "docs" / "BOOK_MAP.md").read_text().strip() == book_map().strip()


def test_every_algorithm_has_a_preset():
    assert {s.name for s in specs()} == set(PRESETS)


@pytest.mark.parametrize("task", [t for t in tasks() if t.name != "lunar_lander"], ids=lambda t: t.name)
def test_task_runs_and_is_reproducible(task):
    def trace():
        env = task.build()
        env.action_space.seed(0)
        obs, _ = env.reset(seed=0)
        out = [np.asarray(obs, float)]
        for _ in range(30):
            if task.name == "tictactoe":
                action = min(env.unwrapped.afterstates(obs))
            else:
                action = env.action_space.sample()
            obs, r, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs) and np.isfinite(r)
            out += [np.asarray(obs, float), np.asarray(r)]
            if terminated or truncated:
                obs, _ = env.reset()
        return np.concatenate([np.ravel(x) for x in out])

    np.testing.assert_array_equal(trace(), trace())


@pytest.mark.parametrize("name", ["sarsa", "true_online_sarsa", "mc_off_policy_prediction", "smdp_q_learning"])
def test_agents_survive_pickling(name, tmp_path):
    agent, env = build(name, "dyna_maze", seed=0)
    train(env, agent, episodes=2, seed=0)
    agent.save(tmp_path / "agent.pkl")
    clone = type(agent).load(tmp_path / "agent.pkl")
    assert clone.act(clone_state := 3) == pickle.loads(pickle.dumps(agent)).act(clone_state)


def test_unknown_names_and_options_are_reported():
    with pytest.raises(KeyError, match="sarsa"):
        build("sarssa", "dyna_maze")
    with pytest.raises(TypeError, match="alpha"):
        build("sarsa", "dyna_maze", learning_rate=0.1)
    with pytest.raises(ValueError, match="Discrete"):
        build("q_learning", gym.make("CartPole-v1"))


def test_any_gymnasium_id_or_env_works():
    for task in ("CartPole-v1", gym.make("CartPole-v1")):
        agent, env = build("reinforce", task, features=lambda e: rlsuite.approach_utils.features.Identity(4), seed=0)
        assert len(train(env, agent, episodes=3, seed=0).returns) == 3


def test_maze_geometry():
    mdp = maze_mdp(["S#", " G"], gamma=0.5)
    assert mdp.P[0, 1, 0] == 1 and mdp.P[2, 1, 3] == 1 and mdp.r[2, 1] == 1  # wall, then goal
