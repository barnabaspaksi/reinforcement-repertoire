"""Every prediction algorithm against the exact value function."""

import numpy as np
import pytest

from rlsuite import run
from rlsuite.approach_utils.features import feature_matrix
from rlsuite.approach_utils.policies import FunctionPolicy
from rlsuite.core import collect
from rlsuite.tasks import get_task

TARGET = FunctionPolicy(lambda s: [0.35, 0.65])
BEHAVIOR = FunctionPolicy(lambda s: [0.5, 0.5])


def exact(env, policy, gamma):
    mdp = env.unwrapped.mdp
    mdp = type(mdp)(mdp.P, mdp.R, mdp.terminal, gamma, mdp.start)
    return mdp.evaluate(np.array([policy.probs(s) for s in range(mdp.n_states)]))


def error(result, policy, gamma):
    truth = exact(result.env, policy, gamma)
    live = np.flatnonzero(~result.env.unwrapped.mdp.terminal)
    estimate = np.array([np.ravel(result.agent.value(s))[0] for s in live])
    return np.sqrt(np.mean((estimate - truth[live]) ** 2))


ON_POLICY = {
    "mc_prediction": {}, "td0": {"alpha": 0.02}, "nstep_td": {"alpha": 0.02}, "gradient_mc": {"alpha": 0.01},
    "semi_gradient_td0": {"alpha": 0.02}, "nstep_semi_gradient_td": {"alpha": 0.02}, "lstd": {}, "lspe": {},
    "memory_based": {"k": 400, "mode": "average"}, "kernel_ridge": {"width": 0.3},
    "interest_emphasis": {"alpha": 0.005, "n": 2}, "offline_lambda_return": {"alpha": 0.01},
    "td_lambda": {"alpha": 0.01}, "truncated_td_lambda": {"alpha": 0.01}, "online_lambda_return": {"alpha": 0.01},
    "true_online_td": {"alpha": 0.01}, "successor_representation": {"alpha": 0.02, "alpha_r": 0.02},
}
OFF_POLICY = {
    "mc_off_policy_prediction": {}, "per_decision_is": {}, "discounting_aware_is": {}, "td0": {"alpha": 0.02},
    "nstep_td": {"alpha": 0.01, "n": 3}, "nstep_td_control_variate": {"alpha": 0.01, "n": 3},
    "semi_gradient_off_policy_td": {"alpha": 0.02}, "residual_gradient": {"alpha": 0.03},
    "gtd2": {"alpha": 0.05, "beta": 0.1}, "tdc": {"alpha": 0.02, "beta": 0.02}, "emphatic_td": {"alpha": 0.002},
    "off_policy_td_lambda": {"alpha": 0.01}, "gtd_lambda": {"alpha": 0.01, "beta": 0.01},
    "htd_lambda": {"alpha": 0.01, "beta": 0.01}, "emphatic_td_lambda": {"alpha": 0.003},
    "horde_gvf": {"alpha": 0.02, "beta": 0.01}, "successor_representation": {"alpha": 0.01, "alpha_r": 0.01},
}


@pytest.mark.parametrize("name", ON_POLICY)
def test_on_policy_values(name):
    result = run(name, "random_walk", episodes=4000, gamma=0.9, policy=TARGET, **ON_POLICY[name])
    assert error(result, TARGET, 0.9) < 0.04


@pytest.mark.parametrize("name", OFF_POLICY)
def test_off_policy_values(name):
    result = run(name, "random_walk", episodes=8000, gamma=0.9, policy=TARGET, behavior=BEHAVIOR, **OFF_POLICY[name])
    assert error(result, TARGET, 0.9) < 0.06


@pytest.mark.parametrize("weighted", [True, False])
def test_discounting_aware_variants(weighted):
    result = run("discounting_aware_is", "random_walk", episodes=8000, gamma=0.8, policy=TARGET, behavior=BEHAVIOR,
                 weighted=weighted)
    assert error(result, TARGET, 0.8) < 0.04


def test_batch_td_solves_the_empirical_model():
    env = get_task("random_walk").build()
    data = collect(env, BEHAVIOR, steps=3000, seed=0)
    direct = run("batch_td", "random_walk", data=data, gamma=0.9).agent.V
    iterated = run("batch_td", "random_walk", data=data, gamma=0.9, solver="iterate").agent.V
    np.testing.assert_allclose(iterated, direct, atol=1e-6)
    np.testing.assert_allclose(direct[1:-1], exact(env, BEHAVIOR, 0.9)[1:-1], atol=0.06)


@pytest.mark.parametrize("name, kw", [("lstd", {}), ("lspe", {}), ("semi_gradient_td0", {"alpha": 2e-3})])
def test_linear_td_fixed_point_on_the_1000_state_walk(name, kw):
    result = run(name, "random_walk_1000", episodes=3000, **kw)
    mdp, policy = result.env.unwrapped.mdp, np.full((1002, 2), 0.5)
    X, D = feature_matrix(result.agent.features, 1002, mdp.terminal), np.diag(mdp.stationary(policy))
    P, r = mdp.under_policy(policy)
    w = np.linalg.solve(X.T @ D @ (X - P @ X), X.T @ D @ r)
    np.testing.assert_allclose(result.agent.w, w, atol=0.12)


def test_gradient_mc_minimises_value_error():
    result = run("gradient_mc", "random_walk_1000", episodes=5000, alpha=2e-4)
    mdp, policy = result.env.unwrapped.mdp, np.full((1002, 2), 0.5)
    mu, v = mdp.stationary(policy), mdp.evaluate(policy)
    X = feature_matrix(result.agent.features, 1002, mdp.terminal)
    best = np.linalg.lstsq(np.sqrt(mu)[:, None] * X, np.sqrt(mu) * v, rcond=None)[0]
    np.testing.assert_allclose(result.agent.w, best, atol=0.1)


def test_baird_divergence_and_its_cures():
    norm = lambda name, **kw: np.linalg.norm(run(name, "baird", **kw).agent.w)
    start = np.linalg.norm([1, 1, 1, 1, 1, 1, 10, 1])
    assert norm("semi_gradient_off_policy_td", alpha=0.01, steps=1000) > 5 * start
    for name in ("tdc", "gtd2"):
        agent = run(name, "baird", alpha=0.005, beta=0.05, steps=30_000).agent
        X = feature_matrix(agent.features, 7)
        assert np.linalg.norm(agent.w) < 1.5 * start
        delta = 0.99 * X[6] @ agent.w - X @ agent.w  # expected TD errors under the target policy
        pbe = np.linalg.norm(X @ np.linalg.pinv(X) @ delta)
        assert pbe < 0.3 * np.linalg.norm(X @ np.linalg.pinv(X) @ (0.99 * X[6] @ [1, 1, 1, 1, 1, 1, 10, 1]
                                                                   - X @ [1, 1, 1, 1, 1, 1, 10, 1]))


def test_successor_representation_matrix():
    agent = run("successor_representation", "random_walk", episodes=4000, gamma=0.9, alpha=0.02).agent
    env = get_task("random_walk").build()
    P, _ = env.unwrapped.mdp.under_policy(np.full((7, 2), 0.5))
    exact_M = np.linalg.inv(np.eye(7) - 0.9 * P)
    np.testing.assert_allclose(agent.M[1:-1, 1:-1], exact_M[1:-1, 1:-1], atol=0.25)


@pytest.mark.parametrize("mode", ["average", "weighted", "linear"])
def test_memory_modes_fit_a_linear_function(mode, rng):
    from rlsuite.algorithms.ch09_on_policy_prediction.memory_based import MemoryBased
    from rlsuite.approach_utils.features import Identity

    agent = MemoryBased(Identity(1, bias=False), BEHAVIOR, k=20, mode=mode)
    for x in rng.uniform(-1, 1, 2000):
        agent.memory.append((np.array([x]), 3 * x))
    assert agent.value([0.2]) == pytest.approx(0.6, abs=0.05)
