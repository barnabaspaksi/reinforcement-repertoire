"""One small experiment per algorithm: a task on which the method makes sense, with working hyperparameters.

They serve as usage examples, as the `demo` command, and as the learning tests in tests/test_presets.py. They are
not tuned and not meant to rank methods against each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .approach_utils.features import Polynomial
from .experiment import Result, run
from .tasks.gymnasium_tasks import CARTPOLE


@dataclass(frozen=True)
class Preset:
    task: str
    run: dict[str, Any] = field(default_factory=dict)  # budget and task options, passed to run()
    hyper: dict[str, Any] = field(default_factory=dict)
    eval_episodes: int = 20


def _p(task, hyper=None, *, evaluate=20, **budget):
    return Preset(task, budget, hyper or {}, evaluate)


def _cartpole_polynomial(env):
    """Quadratic features: least-squares methods extrapolate badly with the finer basis of the task."""
    return Polynomial(-CARTPOLE, CARTPOLE, order=2)


_BLOCKS = [(i // 3) * 7 + j // 3 for i in range(21) for j in range(21)]  # car rental states in 3x3 blocks


_WINDY = {"alpha": 0.5, "epsilon": 0.1}
_MAZE = {"alpha": 0.1, "epsilon": 0.1}
_CAR = {"alpha": 0.5 / 8, "epsilon": 0.0}
_OFF = {"alpha": 0.1, "epsilon": 0.1}
_DQN = {"lr": 2.3e-3, "train_every": 256, "gradient_steps": 128, "target_every": 256, "hidden": (256, 256)}

PRESETS: dict[str, Preset] = {
    # Chapter 2
    "epsilon_greedy_bandit": _p("bandit_testbed", steps=2000),
    "optimistic_greedy_bandit": _p("bandit_testbed", steps=2000),
    "ucb_bandit": _p("bandit_testbed", steps=2000),
    "gradient_bandit": _p("bandit_testbed", steps=2000),
    "linucb": _p("bandit_contextual", steps=2000),
    "thompson_bandit": _p("bandit_testbed", steps=2000),
    "kl_ucb_bandit": _p("bandit_bernoulli", steps=2000),
    "exp3_bandit": _p("bandit_bernoulli", {"horizon": 5000}, steps=5000),
    "gittins_bandit": _p("bandit_bernoulli", {"gamma": 0.99}, steps=2000),
    # Chapter 4 and exact extensions
    "policy_evaluation": _p("gridworld_4x4"),
    "policy_iteration": _p("jacks_car_rental"),
    "modified_policy_iteration": _p("jacks_car_rental"),
    "value_iteration": _p("gambler"),
    "asynchronous_value_iteration": _p("windy_gridworld"),
    "lambda_policy_iteration": _p("gridworld_5x5"),
    "relative_value_iteration": _p("access_control"),
    "linear_programming": _p("gridworld_5x5"),
    "approximate_linear_programming": _p("jacks_car_rental"),
    "aggregation": _p("jacks_car_rental", {"groups": _BLOCKS}),
    "lookahead_rollout": _p("jacks_car_rental", {"lookahead": 2, "rollout_steps": 10}),
    # Chapter 5
    "mc_prediction": _p("blackjack", episodes=20_000),
    "mc_exploring_starts": _p("blackjack", episodes=50_000),
    "mc_on_policy_control": _p("blackjack", episodes=50_000),
    "mc_off_policy_prediction": _p("blackjack", episodes=20_000),
    "mc_off_policy_control": _p("racetrack", {"epsilon": 0.1, "q0": -200.0}, episodes=5000,
                                task_kwargs={"noise": 0.0}),
    "per_decision_is": _p("blackjack", episodes=20_000),
    "discounting_aware_is": _p("random_walk", {"gamma": 0.9}, episodes=5000),
    # Chapter 6
    "td0": _p("random_walk", {"alpha": 0.02, "v0": 0.5}, episodes=2000),
    "batch_td": _p("random_walk", steps=5000),
    "sarsa": _p("windy_gridworld", _WINDY, episodes=300),
    "q_learning": _p("cliff_walking", _WINDY, episodes=500),
    "expected_sarsa": _p("cliff_walking", _WINDY, episodes=500),
    "double_q_learning": _p("cliff_walking", _WINDY, episodes=500),
    "afterstate_td": _p("tictactoe", {"alpha": 0.2}, episodes=10_000),
    # Chapter 7
    "nstep_td": _p("random_walk_19", {"alpha": 0.1}, episodes=1000),
    "nstep_td_control_variate": _p("random_walk_19", {"alpha": 0.1}, episodes=1000),
    "nstep_sarsa": _p("windy_gridworld", {"alpha": 0.3, "epsilon": 0.1}, episodes=300),
    "nstep_off_policy_sarsa": _p("dyna_maze", {**_MAZE, "n": 3}, episodes=300),
    "nstep_sarsa_control_variate": _p("dyna_maze", _MAZE, episodes=300),
    "nstep_tree_backup": _p("dyna_maze", _MAZE, episodes=300),
    "nstep_q_sigma": _p("dyna_maze", _MAZE, episodes=300),
    # Chapter 8
    "q_planning": _p("dyna_maze"),
    "dyna_q": _p("dyna_maze", _MAZE, episodes=50),
    "dyna_q_plus": _p("shortcut_maze", {"alpha": 0.5, "planning_steps": 50}, steps=9000),
    "prioritized_sweeping": _p("dyna_maze", {"epsilon": 0.1}, episodes=50),
    "trajectory_sampling": _p("dyna_maze"),
    "rtdp": _p("windy_gridworld", episodes=200),
    "heuristic_search": _p("windy_gridworld", episodes=100),
    "rollout": _p("cartpole", {"n_sims": 10, "horizon": 30}, episodes=1, steps=200, evaluate=0),
    "mcts": _p("gridworld_4x4", {"n_sims": 300}, episodes=10, evaluate=0),
    "multiagent_rollout": _p("spiders_and_flies", {"n_sims": 1}, episodes=20, evaluate=0),
    # Chapter 9
    "gradient_mc": _p("random_walk_1000", {"alpha": 2e-4}, episodes=5000),
    "semi_gradient_td0": _p("random_walk_1000", {"alpha": 2e-3}, episodes=5000),
    "nstep_semi_gradient_td": _p("random_walk_1000", {"alpha": 2e-3}, episodes=5000),
    "lstd": _p("random_walk_1000", episodes=2000),
    "lspe": _p("random_walk_1000", episodes=2000),
    "memory_based": _p("random_walk_19", {"k": 100, "mode": "average"}, episodes=1000),
    "kernel_ridge": _p("random_walk_19", {"width": 0.5}, episodes=100),
    "interest_emphasis": _p("random_walk_19", {"alpha": 0.02, "n": 2, "gamma": 0.9}, episodes=1000),
    # Chapter 10 and average reward
    "semi_gradient_sarsa": _p("mountain_car", _CAR, episodes=200),
    "nstep_semi_gradient_sarsa": _p("mountain_car", _CAR, episodes=200),
    "differential_sarsa": _p("access_control", {"alpha": 0.01, "beta": 0.01}, steps=300_000),
    "nstep_differential_sarsa": _p("access_control", {"alpha": 0.01, "beta": 0.002}, steps=300_000),
    "r_learning": _p("access_control", {"alpha": 0.01, "beta": 0.01}, steps=300_000),
    "differential_q_learning": _p("access_control", {"alpha": 0.01}, steps=300_000),
    "rvi_q_learning": _p("access_control", {"alpha": 0.02, "reference": "mean"}, steps=300_000),
    # Chapter 11
    "semi_gradient_off_policy_td": _p("baird", {"alpha": 0.01}, steps=1000),
    "semi_gradient_q_learning": _p("mountain_car", _CAR, episodes=200),
    "naive_residual_gradient": _p("random_walk", {"alpha": 0.05}, episodes=5000),
    "residual_gradient": _p("random_walk", {"alpha": 0.05}, episodes=5000),
    "gtd2": _p("baird", {"alpha": 0.005, "beta": 0.05}, steps=20_000),
    "tdc": _p("baird", {"alpha": 0.005, "beta": 0.05}, steps=20_000),
    "emphatic_td": _p("random_walk", {"alpha": 0.005}, episodes=5000),
    "lspi": _p("cartpole", {"features": _cartpole_polynomial, "gamma": 0.95}, steps=20_000),
    "bellman_residual_minimization": _p("dyna_maze", steps=20_000),
    "fitted_q_iteration": _p("cartpole", {"features": _cartpole_polynomial, "gamma": 0.95}, steps=20_000),
    # Chapter 12
    "offline_lambda_return": _p("random_walk_19", {"alpha": 0.05}, episodes=1000),
    "td_lambda": _p("random_walk_19", {"alpha": 0.05}, episodes=1000),
    "truncated_td_lambda": _p("random_walk_19", {"alpha": 0.05}, episodes=1000),
    "online_lambda_return": _p("random_walk_19", {"alpha": 0.05}, episodes=100),
    "true_online_td": _p("random_walk_19", {"alpha": 0.05}, episodes=1000),
    "dutch_trace_mc": _p("random_walk_19", {"alpha": 0.02}, episodes=2000),
    "sarsa_lambda": _p("mountain_car", _CAR, episodes=200),
    "true_online_sarsa": _p("mountain_car", _CAR, episodes=200),
    "off_policy_td_lambda": _p("random_walk_19", {"alpha": 0.05}, episodes=1000),
    "expected_sarsa_lambda": _p("dyna_maze", {**_OFF, "trace": "retrace"}, episodes=300),
    "watkins_q_lambda": _p("mountain_car", _CAR, episodes=200),
    "tree_backup_lambda": _p("mountain_car", _CAR, episodes=200),
    "gtd_lambda": _p("random_walk_19", {"alpha": 0.05, "beta": 0.01}, episodes=1000),
    "gq_lambda": _p("dyna_maze", {**_OFF, "beta": 0.01}, episodes=300),
    "htd_lambda": _p("random_walk_19", {"alpha": 0.05, "beta": 0.01}, episodes=1000),
    "emphatic_td_lambda": _p("random_walk_19", {"alpha": 0.01}, episodes=1000),
    # Chapter 13
    "reinforce": _p("short_corridor", {"alpha_theta": 2**-11}, episodes=5000),
    "reinforce_baseline": _p("short_corridor", {"alpha_theta": 2**-9, "alpha_w": 2**-6}, episodes=3000),
    "actor_critic": _p("cartpole", {"alpha_theta": 0.005, "alpha_w": 0.02}, episodes=500),
    "actor_critic_traces": _p("cartpole", {"alpha_theta": 0.002, "alpha_w": 0.01}, episodes=500),
    "actor_critic_continuing": _p("access_control", {"alpha_theta": 0.01, "alpha_w": 0.05}, steps=300_000),
    "natural_actor_critic": _p("cartpole", {"alpha_theta": 0.02, "alpha_w": 0.02, "alpha_u": 0.02}, episodes=500),
    # Chapter 17 and exploration
    "horde_gvf": _p("random_walk", {"alpha": 0.02, "gamma": 0.9}, episodes=3000),
    "successor_representation": _p("random_walk", {"alpha": 0.05, "gamma": 0.9}, episodes=3000),
    "smdp_q_learning": _p("four_rooms", {"alpha": 0.2}, episodes=300),
    "intra_option_q_learning": _p("four_rooms", {"alpha": 0.2}, episodes=300),
    "rmax": _p("river_swim", {"m": 20}, steps=20_000),
    "psrl": _p("river_swim", {"resample_every": 100}, steps=20_000),
    "ucb_q_learning": _p("river_swim", {"c": 0.05}, steps=100_000),
    # Deep
    "dqn": _p("cartpole", _DQN, steps=40_000),
    "double_dqn": _p("cartpole", _DQN, steps=40_000),
    "dueling_dqn": _p("cartpole", _DQN, steps=40_000),
    "prioritized_dqn": _p("cartpole", {**_DQN, "lr": 1e-3}, steps=40_000),
    "qr_dqn": _p("cartpole", _DQN, steps=40_000),
    "a2c": _p("cartpole", {"lr": 2e-3, "n_steps": 128, "entropy_coef": 0.0}, steps=60_000),
    "ppo": _p("cartpole", steps=40_000),
    "trpo": _p("cartpole", steps=40_000),
    "ddpg": _p("pendulum", steps=10_000),
    "td3": _p("pendulum", steps=10_000),
    "sac": _p("pendulum", steps=10_000),
}


def demo(algorithm: str, *, seed: int = 0) -> Result:
    """Run the preset. Planners at decision time do not learn, so their run is already the evaluation."""
    if algorithm not in PRESETS:
        raise KeyError(f"no preset for {algorithm!r}; use run(algorithm, task, ...)")
    preset = PRESETS[algorithm]
    return run(algorithm, preset.task, seed=seed, eval_episodes=preset.eval_episodes, **preset.run, **preset.hyper)
