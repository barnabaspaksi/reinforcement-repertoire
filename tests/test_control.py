"""Control algorithms: tabular ones must find optimal behaviour, the presets must solve their tasks."""

import numpy as np
import pytest

from rlsuite import PRESETS, demo, run, specs
from rlsuite.core import collect
from rlsuite.tasks import get_task

TABULAR = {
    "sarsa": {}, "q_learning": {}, "expected_sarsa": {}, "double_q_learning": {}, "nstep_sarsa": {},
    "nstep_off_policy_sarsa": {"n": 2, "alpha": 0.05}, "nstep_sarsa_control_variate": {}, "nstep_tree_backup": {},
    "nstep_q_sigma": {}, "dyna_q": {}, "dyna_q_plus": {"kappa": 1e-4}, "prioritized_sweeping": {"alpha": 0.5},
    "mc_on_policy_control": {}, "mc_exploring_starts": {}, "mc_off_policy_control": {"q0": -20.0},
    "semi_gradient_sarsa": {}, "semi_gradient_q_learning": {}, "nstep_semi_gradient_sarsa": {}, "sarsa_lambda": {},
    "true_online_sarsa": {}, "expected_sarsa_lambda": {}, "watkins_q_lambda": {}, "tree_backup_lambda": {},
    "gq_lambda": {}, "smdp_q_learning": {}, "intra_option_q_learning": {},
}


@pytest.mark.parametrize("name", TABULAR)
def test_gridworld_policy_is_optimal(name):
    kw = {"alpha": 0.1, "epsilon": 0.2, **TABULAR[name]}
    if name.startswith("mc_"):
        kw.pop("alpha")
    if name == "mc_exploring_starts":
        kw.pop("epsilon")
    agent = run(name, "gridworld_4x4", episodes=3000, gamma=0.9, **kw).agent
    best = run("value_iteration", "gridworld_4x4", gamma=0.9).agent.solution
    loss = [best.V[s] - best.Q[s, agent.act(s)] for s in range(1, 15)]
    assert np.mean(np.array(loss) > 1e-6) <= 0.15  # noisy ties may flip in at most two states


@pytest.mark.parametrize("name", ["q_planning", "trajectory_sampling", "lookahead_rollout"])
def test_approximate_planners_reach_the_optimum(name):
    kw = {"lookahead": 40} if name == "lookahead_rollout" else {}
    V = run(name, "gridworld_4x4", gamma=0.9, **kw).agent.solution.V
    np.testing.assert_allclose(V, run("value_iteration", "gridworld_4x4", gamma=0.9).agent.solution.V, atol=0.05)


def test_rtdp_and_heuristic_search_find_optimal_paths():
    for name in ("rtdp", "heuristic_search"):
        result = run(name, "windy_gridworld", episodes=100, eval_episodes=1)
        assert result.evaluation.returns == [-15]


def test_newton_property_of_lookahead():
    """One-step lookahead on v_mu is policy iteration: better than mu, and exact for J = v*."""
    best = run("value_iteration", "gridworld_5x5").agent.solution
    improved = run("lookahead_rollout", "gridworld_5x5", J=best.V + 0.1).agent
    np.testing.assert_allclose(improved.mdp.evaluate(improved.solution.policy), best.V, atol=1e-6)


def test_aggregation_bounds():
    best = run("value_iteration", "gridworld_5x5").agent.solution.V
    exact = run("aggregation", "gridworld_5x5").agent.solution.V  # every state its own group
    np.testing.assert_allclose(exact, best, atol=1e-6)
    groups = [s // 5 for s in range(25)]
    coarse = run("aggregation", "gridworld_5x5", groups=groups).agent.solution.info["r"][groups]
    spread = max(np.ptp(best[5 * g : 5 * g + 5]) for g in range(5))
    assert np.abs(coarse - best).max() <= spread / (1 - 0.9) + 1e-9


def test_approximate_lp_is_an_upper_bound():
    agent = run("approximate_linear_programming", "jacks_car_rental").agent
    best = run("policy_iteration", "jacks_car_rental").agent.solution.V
    assert (agent.solution.V >= best - 1e-4).all()
    loss = best - agent.mdp.evaluate(agent.solution.policy)
    assert loss.max() < 0.05 * best.max()


@pytest.mark.parametrize("name", ["lspi", "fitted_q_iteration", "bellman_residual_minimization"])
def test_batch_methods_match_exact_q(name):
    env = get_task("dyna_maze").build()
    data = collect(env, get_uniform(4), steps=20_000, seed=0)
    Q = np.array([run(name, "dyna_maze", data=data, gamma=0.95).agent.q(s) for s in [18]])
    best = run("value_iteration", "dyna_maze").agent.solution.Q
    np.testing.assert_allclose(Q[0], best[18], atol=0.03)


def get_uniform(n):
    from rlsuite.approach_utils.policies import UniformPolicy

    return UniformPolicy(n)


@pytest.mark.parametrize("name, floor", [("differential_sarsa", 2.6), ("nstep_differential_sarsa", 2.6),
                                         ("r_learning", 2.6), ("differential_q_learning", 2.6),
                                         ("rvi_q_learning", 2.5), ("actor_critic_continuing", 2.4)])
def test_average_reward_control(name, floor):
    """The optimum is 2.748; accepting everyone gives about 2.25 or less."""
    assert demo(name).evaluation.reward_rate() > floor


@pytest.mark.parametrize("name", ["rmax", "psrl", "ucb_q_learning"])
def test_directed_exploration_in_river_swim(name):
    assert demo(name).evaluation.reward_rate() > 0.4  # epsilon-greedy tends to stay at the 0.005 end


def test_maximization_bias():
    """Double Q-learning takes the bad action less often than Q-learning (S&B Figure 6.5)."""
    def wrong(name):
        counts = 0
        for seed in range(30):
            agent = run(name, "maximization_bias", episodes=100, seed=seed, alpha=0.1, epsilon=0.1).agent
            n = agent.N if name == "q_learning" else agent.Ns.sum(0)
            counts += n[0, 0]
        return counts

    assert wrong("double_q_learning") < 0.7 * wrong("q_learning")


def test_dyna_q_plus_finds_the_shortcut():
    plus = run("dyna_q_plus", "shortcut_maze", steps=9000, alpha=0.5, planning_steps=50, eval_episodes=1)
    assert plus.evaluation.lengths[0] <= 12  # the old path has 16 steps, the shortcut 10


def test_multiagent_rollout_improves_on_the_heuristic():
    from rlsuite.core import evaluate
    from rlsuite.core.agent import ActingAgent

    task = get_task("spiders_and_flies")
    env = task.build()
    policy = task.policy(env)

    class Base(ActingAgent):
        def act(self, obs):
            return int(policy.probs(obs).argmax())

    base = evaluate(env, Base(), episodes=30, seed=0).mean_return()
    better = run("multiagent_rollout", "spiders_and_flies", episodes=30, n_sims=1).history.mean_return()
    joint = run("rollout", "spiders_and_flies", episodes=30, n_sims=1).history.mean_return()
    assert better > base and joint > base


def test_mcts_plays_optimally_in_a_small_grid():
    from rlsuite import build

    agent, _ = build("mcts", "gridworld_4x4", seed=0, n_sims=400)
    best = run("value_iteration", "gridworld_4x4").agent.solution
    assert np.mean([best.Q[s, agent.act(s)] >= best.V[s] - 1e-6 for s in range(1, 15)]) >= 0.9


SOLVED = {  # evaluation return that counts as solved, for presets not covered above
    "afterstate_td": 0.85, "actor_critic": 400, "actor_critic_traces": 400, "natural_actor_critic": 400,
    "reinforce": -20, "reinforce_baseline": -20, "semi_gradient_sarsa": -200, "nstep_semi_gradient_sarsa": -200,
    "semi_gradient_q_learning": -200, "sarsa_lambda": -200, "true_online_sarsa": -200, "watkins_q_lambda": -200,
    "tree_backup_lambda": -200, "lspi": 150, "fitted_q_iteration": 150, "smdp_q_learning": 0.99,
    "intra_option_q_learning": 0.99, "mc_off_policy_control": -20, "mc_exploring_starts": -0.5,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", SOLVED)
def test_presets_solve_their_tasks(name):
    assert demo(name).evaluation.mean_return() > SOLVED[name]


BANDITS = [s.name for s in specs(kind="bandit")]


@pytest.mark.parametrize("name", BANDITS)
def test_bandits_beat_uniform_choice(name):
    preset, regret = PRESETS[name], []
    for seed in range(5):
        env_log = []

        def spy(_, __, history, log=env_log):
            log.append(history.reward_rate(500))

        run(name, preset.task, seed=seed, callback=spy, **preset.run, **preset.hyper)
        uniform = run("epsilon_greedy_bandit", preset.task, seed=seed, epsilon=1.0, **preset.run)
        regret.append(env_log[0] - uniform.history.reward_rate(500))
    assert np.mean(regret) > 0.2
