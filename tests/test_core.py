"""Runner semantics, agent-state seam, features, policies and the command line."""

import gymnasium as gym
import numpy as np
import pytest

from rlsuite import run
from rlsuite.approach_utils.features import (
    RBF,
    CoarseCoding,
    Fourier,
    Identity,
    Polynomial,
    TileCoding,
    require_binary,
)
from rlsuite.approach_utils.policy_param import GaussianPolicy, SoftmaxPolicy
from rlsuite.approach_utils.schedules import Linear, Power, as_schedule
from rlsuite.approach_utils.simulators import EnvSimulator
from rlsuite.cli import main
from rlsuite.core import AgentStateWrapper, HistoryWindow, TabularMDP, mdp_from_env, train
from rlsuite.core.agent import ActingAgent, agent_rng


class Recorder(ActingAgent):
    def __init__(self):
        self.ends = []

    def act(self, obs):
        return 0

    def end(self, reward, obs, terminated):
        self.ends.append(terminated)


class Loop(gym.Env):
    """Endless environment with reward 1."""

    observation_space, action_space = gym.spaces.Discrete(1), gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return 0, {}

    def step(self, a):
        return 0, 1.0, False, False, {}


def test_time_limits_are_truncation_not_termination():
    agent = Recorder()
    history = train(gym.wrappers.TimeLimit(Loop(), 5), agent, episodes=2, steps=8)
    assert agent.ends == [False, False] and history.lengths == [5, 3]


def test_bootstrapping_at_truncation():
    """With reward 1 for ever, v = 1/(1-gamma), although every episode is cut after 5 steps."""
    env = gym.wrappers.TimeLimit(Loop(), 5)
    for name, kw in (("q_learning", {}), ("sarsa", {}), ("nstep_tree_backup", {}), ("nstep_sarsa", {}),
                     ("mc_on_policy_control", {"alpha": 0.1})):
        agent = run(name, env, episodes=2000, gamma=0.9, **kw).agent
        assert agent.Q[0, 0] == pytest.approx(10.0, rel=0.02), name


def test_history_window():
    env = gym.make("FrozenLake-v1")
    wrapped = AgentStateWrapper(env, HistoryWindow(env, k=3))
    state, _ = wrapped.reset(seed=0)
    assert state.shape == (3 * 16 + 2 * 4,) and state.sum() == 1
    state, *_ = wrapped.step(2)
    assert state.sum() == 3 and state[3 * 16 + 4 + 2] == 1  # two observations and the latest action
    assert wrapped.observation_space.contains(state)


def test_memory_restores_hidden_velocities():
    """CartPole without velocities: two observations determine them, one does not."""
    class Hide(gym.ObservationWrapper):
        observation_space = gym.spaces.Box(-5, 5, (2,), np.float64)

        def observation(self, obs):
            return np.asarray(obs[[0, 2]], float)

    def unexplained_variance(k):
        env = Hide(gym.make("CartPole-v1"))
        env = AgentStateWrapper(env, HistoryWindow(env, k=k))
        env.action_space.seed(0)
        env.reset(seed=0)
        states, velocity = [], []
        for _ in range(3000):
            state, _, terminated, _, _ = env.step(env.action_space.sample())
            states.append(state)
            velocity.append(env.unwrapped.state[1])
            if terminated:
                env.reset()
        X, y = np.column_stack([states, np.ones(len(states))]), np.array(velocity)
        return np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) / np.var(y)

    assert unexplained_variance(2) < 0.05 and unexplained_variance(1) > 0.2


@pytest.mark.parametrize("features", [
    Polynomial([-1, -1], [1, 1]), Fourier([-1, -1], [1, 1]), RBF([-1, -1], [1, 1]), CoarseCoding([-1, -1], [1, 1]),
    TileCoding([-1, -1], [1, 1]), TileCoding([-1, -1], [1, 1], hash_size=256),
    TileCoding([-1, -1], [1, 1], groups=[(0, 1), (0,), (1,)]),
], ids=lambda f: type(f).__name__)
def test_feature_maps(features, rng):
    for obs in [*rng.uniform(-1, 1, (50, 2)), np.array([-1.0, -1.0]), np.array([1.0, 1.0]), np.array([9.0, -9.0])]:
        x = features(obs)
        assert x.shape == (features.n,) and np.isfinite(x).all()


def test_tile_coding_structure():
    f = TileCoding([0, 0], [1, 1], tiles=4, tilings=8)
    x = f([0.3, 0.7])
    assert x.sum() == 8 and x @ f([0.3, 0.7]) == 8
    assert 0 < x @ f([0.4, 0.7]) < 8  # a near point shares some tiles
    assert x @ f([0.9, 0.1]) == 0  # a far point shares none
    assert len({tuple(f.active(p)) for p in np.random.default_rng(0).uniform(size=(500, 2))}) > 100
    require_binary(x)
    with pytest.raises(ValueError):
        require_binary(np.array([0.5]))


@pytest.mark.parametrize("make, action", [(lambda: SoftmaxPolicy(Identity(3), 4), 2),
                                          (lambda: GaussianPolicy(Identity(3), 2), np.array([0.7, -1.1]))])
def test_score_function_against_finite_differences(make, action, rng):
    pi, x = make(), Identity(3)([0.5, -1.0, 2.0])
    pi.theta = rng.normal(scale=0.2, size=pi.theta.shape)

    def log_p(theta):
        pi.theta = theta
        if isinstance(pi, SoftmaxPolicy):
            return np.log(pi.probs(x)[action])
        mu, sigma = pi.moments(x)
        return np.sum(-0.5 * ((action - mu) / sigma) ** 2 - np.log(sigma))

    theta, numeric = pi.theta.copy(), np.zeros_like(pi.theta)
    for i in np.ndindex(theta.shape):
        d = np.zeros_like(theta)
        d[i] = 1e-6
        numeric[i] = (log_p(theta + d) - log_p(theta - d)) / 2e-6
    pi.theta = theta
    np.testing.assert_allclose(pi.grad_log(x, action), numeric, atol=1e-6)


def test_schedules():
    assert as_schedule("1/n")(4) == 0.25 and as_schedule(0.3)(99) == 0.3
    assert Power(1.0, 0.5, floor=0.2)(100) == 0.2 and Linear(1.0, 0.0, 10)(5) == 0.5


def test_simulated_futures_are_not_clairvoyant():
    env = gym.make("FrozenLake-v1")
    env.reset(seed=0)
    sim = EnvSimulator(env, np.random.default_rng(0))
    outcomes = {sim.step(sim.root(0), 2)[1] for _ in range(50)}
    assert len(outcomes) == 3 and env.unwrapped.s == 0  # all slips occur; the real environment is untouched


def test_agent_and_environment_do_not_share_random_numbers():
    """Both are usually given the same seed. The transition must not depend on the draw behind the action."""
    env = gym.make("FrozenLake-v1")
    env.reset(seed=3)
    assert not np.allclose(agent_rng(3).random(8), np.random.default_rng(3).random(8))
    assert not np.allclose(agent_rng(3).random(8), agent_rng(3, stream=2).random(8))


def test_model_extraction_from_gymnasium():
    for name in ("FrozenLake-v1", "CliffWalking-v1", "Taxi"):
        mdp = mdp_from_env(gym.make(name), 0.99)
        assert np.allclose(mdp.P[~mdp.terminal].sum(-1), 1)
    with pytest.raises(ValueError):
        mdp_from_env(gym.make("CartPole-v1"))


def test_mdp_validation():
    with pytest.raises(ValueError):
        TabularMDP(np.full((2, 1, 2), 0.4), np.zeros((2, 1, 2)), [False, False])


def test_command_line(capsys, tmp_path):
    main(["list", "--chapter", "6"])
    main(["tasks"])
    main(["info", "sarsa"])
    main(["demo", "policy_evaluation"])
    main(["run", "sarsa", "windy_gridworld", "--episodes", "20", "--eval", "0", "--set", "alpha=0.5", "--task-set",
          "kings_moves=True", "--save", str(tmp_path / "a.pkl")])
    out = capsys.readouterr().out
    assert "q_learning" in out and "Convergence:" in out and "-14" in out and (tmp_path / "a.pkl").exists()
