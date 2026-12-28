"""Algorithms that must coincide in special cases. These catch errors that learning curves hide."""

import numpy as np
import pytest

from rlsuite import build
from rlsuite.approach_utils.features import Table
from rlsuite.approach_utils.policies import FunctionPolicy
from rlsuite.core import train

FEATURES = np.random.default_rng(7).normal(size=(21, 6)) / 3
BEHAVIOR = FunctionPolicy(lambda s: [0.6, 0.4])
TARGET = FunctionPolicy(lambda s: [0.3, 0.7])


def linear(name, episodes=5, task="random_walk_19", features=None, **kw):
    kw = {"alpha": 0.03, "features": features or Table(FEATURES), **kw}
    agent, env = build(name, task, seed=1, **kw)
    train(env, agent, episodes=episodes, seed=1)
    return agent.w


def table(name, episodes=20, task="dyna_maze", **kw):
    agent, env = build(name, task, seed=1, **{"alpha": 0.2, "epsilon": 0.3, "q0": 0.1, **kw})
    train(env, agent, episodes=episodes, steps=3000, seed=1)
    return agent.Q


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9, 1.0])
def test_true_online_td_equals_online_lambda_return(lam):
    kw = {"lam": lam, "gamma": 0.95}
    np.testing.assert_allclose(linear("true_online_td", **kw), linear("online_lambda_return", **kw), atol=1e-10)


def test_dutch_trace_mc_equals_gradient_mc():
    np.testing.assert_allclose(linear("dutch_trace_mc"), linear("gradient_mc"), atol=1e-10)


def test_offline_lambda_return_limits():
    np.testing.assert_allclose(linear("offline_lambda_return", lam=1.0), linear("gradient_mc"), atol=1e-10)


@pytest.mark.parametrize("name, kw", [
    ("td_lambda", {"lam": 0.0}), ("true_online_td", {"lam": 0.0}), ("truncated_td_lambda", {"lam": 0.7, "n": 1}),
    ("nstep_semi_gradient_td", {"n": 1}), ("off_policy_td_lambda", {"lam": 0.0}),
    ("gtd_lambda", {"lam": 0.0, "beta": 0.0}),
    ("tdc", {"beta": 0.0}), ("htd_lambda", {"lam": 0.0}), ("horde_gvf", {"lam": 0.0, "beta": 0.0}),
    ("semi_gradient_off_policy_td", {}),
])
def test_reductions_to_td0(name, kw):
    reference = linear("semi_gradient_td0", gamma=0.9)
    np.testing.assert_allclose(np.ravel(linear(name, gamma=0.9, **kw)), reference, atol=1e-10)


def test_htd_is_td_lambda_on_policy():
    kw = {"lam": 0.8, "gamma": 0.95}
    np.testing.assert_allclose(linear("htd_lambda", **kw), linear("td_lambda", **kw), atol=1e-10)


def test_emphatic_limits():
    kw = {"gamma": 0.9, "policy": TARGET, "behavior": BEHAVIOR}
    np.testing.assert_allclose(linear("emphatic_td_lambda", lam=0.0, **kw), linear("emphatic_td", **kw), atol=1e-10)
    reference = linear("off_policy_td_lambda", lam=1.0, **kw)
    np.testing.assert_allclose(linear("emphatic_td_lambda", lam=1.0, **kw), reference, atol=1e-10)


def test_off_policy_gradient_reductions():
    kw = {"gamma": 0.9, "policy": TARGET, "behavior": BEHAVIOR, "beta": 0.02}
    np.testing.assert_allclose(linear("horde_gvf", lam=0.6, **kw)[0], linear("gtd_lambda", lam=0.6, **kw), atol=1e-10)
    kw = {"gamma": 0.9, "beta": 0.02}  # on-policy, where the extra ratio in TDC is one
    np.testing.assert_allclose(linear("gtd_lambda", lam=0.0, **kw), linear("tdc", **kw), atol=1e-10)


def test_interest_emphasis_without_bootstrapping_weight():
    """For gamma^n = 0 the emphasis is the interest, here 1."""
    kw = {"gamma": 0.0, "n": 1}
    np.testing.assert_allclose(linear("interest_emphasis", **kw), linear("semi_gradient_td0", gamma=0.0), atol=1e-12)


@pytest.mark.parametrize("name, kw, other", [
    ("nstep_sarsa", {"n": 1}, "sarsa"),
    ("nstep_sarsa", {"n": 1, "expected": True}, "expected_sarsa"),
    ("nstep_tree_backup", {"n": 1}, "q_learning"),
    ("nstep_sarsa_control_variate", {"n": 1}, "q_learning"),
    ("nstep_q_sigma", {"n": 1}, "q_learning"),
    ("expected_sarsa", {"target": "greedy"}, "q_learning"),
    ("dyna_q", {"planning_steps": 0}, "q_learning"),
])
def test_tabular_reductions(name, kw, other):
    np.testing.assert_allclose(table(name, **kw), table(other), atol=1e-12)


def test_q_sigma_ends():
    np.testing.assert_allclose(table("nstep_q_sigma", sigma=0.0), table("nstep_tree_backup"), atol=1e-12)
    np.testing.assert_allclose(table("nstep_q_sigma", sigma=1.0), table("nstep_sarsa_control_variate"), atol=1e-12)


def test_long_nstep_is_monte_carlo():
    kw = {"task": "gridworld_4x4", "q0": 0.0, "epsilon": 1.0}
    long = table("nstep_sarsa", n=10_000, episodes=1, **kw)
    agent, env = build("mc_on_policy_control", "gridworld_4x4", seed=1, alpha=0.2, epsilon=1.0)
    # every-visit n-step and first-visit MC agree on pairs visited exactly once
    train(env, agent, episodes=1, seed=1)
    nagent, env = build("nstep_sarsa", "gridworld_4x4", seed=1, alpha=0.2, epsilon=1.0, n=10_000)
    train(env, nagent, episodes=1, seed=1)
    once = nagent.N == 1
    assert once.any()
    np.testing.assert_allclose(long[once], agent.Q[once])


@pytest.mark.parametrize("linear_name, tabular_name", [
    ("semi_gradient_sarsa", "sarsa"), ("semi_gradient_q_learning", "q_learning"),
    ("nstep_semi_gradient_sarsa", "nstep_sarsa"),
])
def test_one_hot_features_give_the_tabular_method(linear_name, tabular_name):
    out = []
    for name in (linear_name, tabular_name):
        agent, env = build(name, "dyna_maze", seed=1, alpha=0.2, epsilon=0.3)
        train(env, agent, steps=2000, seed=1)
        out.append(agent.W.T if name == linear_name else agent.Q)
    np.testing.assert_allclose(*out, atol=1e-12)


@pytest.mark.parametrize("name", ["true_online_sarsa", "sarsa_lambda", "expected_sarsa_lambda", "watkins_q_lambda",
                                  "tree_backup_lambda", "gq_lambda"])
def test_control_traces_with_lambda_zero(name):
    other = "semi_gradient_sarsa" if "sarsa" in name and "expected" not in name else "semi_gradient_q_learning"
    kw = {"lam": 0.0, **({"beta": 0.0} if name == "gq_lambda" else {}),
          **({"trace": "accumulating"} if name == "sarsa_lambda" else {})}
    out = []
    for n, extra in ((name, kw), (other, {})):
        agent, env = build(n, "dyna_maze", seed=1, alpha=0.2, epsilon=0.3, **extra)
        train(env, agent, steps=2000, seed=1)
        out.append(agent.W)
    np.testing.assert_allclose(*out, atol=1e-12)


def test_options_reduce_to_q_learning():
    out = []
    for name in ("q_learning", "smdp_q_learning", "intra_option_q_learning"):
        agent, env = build(name, "dyna_maze", seed=1, alpha=0.2, epsilon=0.0)
        # drive all agents with the same data: a fixed random policy
        rng, (s, _) = np.random.default_rng(0), env.reset(seed=0)
        agent.start(s)
        for _ in range(500):
            a = int(rng.integers(4))
            s2, r, done, _, _ = env.step(a)
            if name != "q_learning":
                agent._o, agent._s0, agent._R, agent._discount = a, s, 0.0, 1.0
            agent._update(s, a, r, s2, None, done)
            s = env.reset()[0] if done else s2
        out.append(agent.Q)
    np.testing.assert_allclose(out[1], out[0])
    np.testing.assert_allclose(out[2], out[0])


def test_actor_critic_traces_with_lambda_zero():
    out = []
    for name, kw in (("actor_critic", {}), ("actor_critic_traces", {"lam_theta": 0.0, "lam_w": 0.0})):
        agent, env = build(name, "cartpole", seed=1, **kw)
        train(env, agent, episodes=5, seed=1)
        out.append(agent.pi.theta)
    np.testing.assert_allclose(*out, atol=1e-12)
