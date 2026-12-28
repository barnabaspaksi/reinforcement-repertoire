"""Numbers printed in Sutton & Barto, or known in closed form."""

import numpy as np
import pytest

from rlsuite import build, run
from rlsuite.algorithms.ch02_bandits.gittins_index import gittins_table
from rlsuite.core import mdp_from_env
from rlsuite.tasks.gymnasium_tasks import blackjack

EXACT_SOLVERS = ["policy_iteration", "modified_policy_iteration", "value_iteration", "asynchronous_value_iteration",
                 "lambda_policy_iteration", "linear_programming"]


def solution(name, task, **kw):
    return run(name, task, **kw).agent.solution


def test_example_3_5_random_policy():
    V = solution("policy_evaluation", "gridworld_5x5").V.reshape(5, 5)
    np.testing.assert_allclose(V[0], [3.3, 8.8, 4.4, 5.3, 1.5], atol=0.05)
    np.testing.assert_allclose(V[4], [-1.9, -1.3, -1.2, -1.4, -2.0], atol=0.05)


@pytest.mark.parametrize("solver", EXACT_SOLVERS)
def test_example_3_8_optimal_values(solver):
    V = solution(solver, "gridworld_5x5").V.reshape(5, 5)
    np.testing.assert_allclose(V[0], [22.0, 24.4, 22.0, 19.4, 17.5], atol=0.05)
    np.testing.assert_allclose(V[4], [14.4, 16.0, 14.4, 13.0, 11.7], atol=0.05)


def test_example_4_1_values_for_both_sweep_types():
    expected = [0, -14, -20, -22, -14, -18, -20, -20, -20, -20, -18, -14, -22, -20, -14, 0]
    for in_place in (True, False):
        np.testing.assert_allclose(solution("policy_evaluation", "gridworld_4x4", in_place=in_place).V, expected,
                                   atol=1e-6)


@pytest.mark.parametrize("solver", EXACT_SOLVERS)
@pytest.mark.parametrize("task, gamma", [("gambler", 1.0), ("windy_gridworld", 1.0), ("frozen_lake", 0.99)])
def test_solvers_agree(solver, task, gamma):
    reference = solution("value_iteration", task, gamma=gamma, tol=1e-12).V
    result = solution(solver, task, gamma=gamma)
    np.testing.assert_allclose(result.V, reference, atol=1e-5)
    np.testing.assert_allclose(result.policy.sum(1), 1.0)


def test_gambler_closed_form():
    V = solution("value_iteration", "gambler").V  # bold play is optimal for p < 1/2
    np.testing.assert_allclose(V[[25, 50, 75]], [0.16, 0.4, 0.64], atol=1e-8)


def test_jacks_car_rental_policy():
    initial = np.zeros((441, 11))
    initial[:, 5] = 1.0  # never move cars
    result = solution("policy_iteration", "jacks_car_rental", policy=initial)
    moves = result.policy.argmax(1).reshape(21, 21) - 5
    assert result.iterations == 5  # pi_0 ... pi_4, as in Figure 4.2
    assert moves[20, 0] == 5 and moves[0, 20] == -4 and moves[0, 0] == 0


def test_mcqueen_bounds_are_faster_and_correct():
    plain = solution("value_iteration", "recycling_robot", tol=1e-9)
    bounded = solution("value_iteration", "recycling_robot", tol=1e-8, bounds=True)
    np.testing.assert_allclose(bounded.V, plain.V, atol=1e-6)
    assert bounded.iterations < plain.iterations / 2


@pytest.mark.parametrize("weighted, tol", [(True, 0.01), (False, 0.05)])
def test_example_5_4_blackjack_state(weighted, tol):
    """Dealer shows 2, player has 13 with a usable ace; the value of sticking only on 20 or 21 is -0.27726."""
    env = blackjack()
    env.reset(seed=0)
    base = env.unwrapped
    agent, _ = build("mc_off_policy_prediction", "blackjack", seed=0, weighted=weighted)
    state = int(np.ravel_multi_index((13, 2, 1), env.sizes))
    for _ in range(40_000):
        base.player, base.dealer = [1, 2], [2, min(int(base.np_random.integers(1, 14)), 10)]
        a = agent.start(state)
        while True:
            obs, r, done, _, _ = env.step(a)
            if done:
                agent.end(r, obs, True)
                break
            a = agent.step(r, obs)
    assert agent.V[state] == pytest.approx(-0.27726, abs=tol)


def test_example_5_5_infinite_variance():
    weighted = run("mc_off_policy_prediction", "infinite_variance", episodes=2000).agent
    ordinary = run("mc_off_policy_prediction", "infinite_variance", episodes=2000, weighted=False).agent
    assert weighted.V[0] == pytest.approx(1.0)  # exact: every weighted return is 1
    assert ordinary.V[0] != pytest.approx(1.0, abs=1e-3)


def test_shortest_paths():
    assert -solution("value_iteration", "windy_gridworld").V[30] == 15
    assert -solution("value_iteration", "windy_gridworld", task_kwargs={"kings_moves": True}).V[30] == 7
    assert -solution("value_iteration", "cliff_walking").V[36] == 13
    V = solution("value_iteration", "dyna_maze").V
    assert V[18] == pytest.approx(0.95**13)  # 14 steps


def test_short_corridor_optimum():
    """Example 13.1: right with probability about 0.59 gives value -11.6."""
    _, env = build("reinforce", "short_corridor")
    mdp = mdp_from_env(env)
    p = np.linspace(0.05, 0.95, 901)
    v = [mdp.evaluate(np.tile([1 - q, q], (4, 1)))[0] for q in p]
    assert p[np.argmax(v)] == pytest.approx(0.586, abs=0.005) and max(v) == pytest.approx(-11.66, abs=0.01)


def test_gittins_indices():
    """Table values for a uniform prior (Gittins, Glazebrook & Weber, 2011)."""
    assert gittins_table(0.9, 200, 2000)[0, 0] == pytest.approx(0.7029, abs=5e-4)
    G = gittins_table(0.95, 300, 1000)
    assert G[0, 0] == pytest.approx(0.7614, abs=1e-3)
    assert G[1, 0] > G[0, 0] > G[0, 1]


def test_average_reward_solution_matches_simulation():
    result = run("relative_value_iteration", "access_control", eval_episodes=1, eval_steps=200_000)
    assert result.evaluation.reward_rate() == pytest.approx(result.agent.solution.info["gain"], abs=0.03)
