"""Standard Gymnasium environments with bounds, features and finite views that suit the algorithms here."""

import gymnasium as gym
import numpy as np

from ..approach_utils.features import Fourier, TileCoding
from ..approach_utils.policies import FunctionPolicy, UniformPolicy
from .spec import register_task
from .task_utils import Binning, DiscreteActions, FlattenDiscrete


def _make(env_id, **kwargs):
    return gym.make(env_id, disable_env_checker=True, **kwargs)


# --- finite state spaces, with a model -------------------------------------------------------------------------


@register_task("cliff_walking", gamma=1.0, book="Example 6.6", max_steps=1000)
def cliff_walking(slippery=False):
    """CliffWalking-v1: the optimal path along the cliff returns -13, the safe one about -17."""
    return _make("CliffWalking-v1", is_slippery=slippery)


@register_task("frozen_lake", gamma=0.99)
def frozen_lake(size="4x4", slippery=True):
    """FrozenLake-v1: stochastic grid with reward 1 at the goal only."""
    return _make("FrozenLake-v1", map_name=size, is_slippery=slippery)


@register_task("taxi", gamma=0.99)
def taxi():
    """Taxi: 500 states, pick up and deliver a passenger. The newest registered version is used."""
    return _make("Taxi")


def _stick_on_20(obs):
    player, _, _ = np.unravel_index(int(obs), (32, 11, 2))
    return [1.0, 0.0] if player >= 20 else [0.0, 1.0]


@register_task("blackjack", gamma=1.0, book="Examples 5.1, 5.3 and 5.4",
               policy=lambda env: FunctionPolicy(_stick_on_20), behavior=lambda env: UniformPolicy(2))
def blackjack():
    """Blackjack-v1 with the rules of the book; the observation (sum, dealer, usable ace) is flattened to an index."""
    return FlattenDiscrete(_make("Blackjack-v1", sab=True))


# --- continuous state spaces -----------------------------------------------------------------------------------

CARTPOLE = np.array([2.4, 3.0, 0.21, 3.5])
CAR_LOW, CAR_HIGH = np.array([-1.2, -0.07]), np.array([0.6, 0.07])


@register_task("cartpole", gamma=0.99, book="Example 3.4",
               features=lambda env: Fourier(-CARTPOLE, CARTPOLE, order=3, coupling=2),
               tabular=lambda env: Binning(env, -CARTPOLE, CARTPOLE, (3, 6, 10, 6)))
def cartpole():
    """CartPole-v1: keep the pole upright, +1 per step, at most 500."""
    return _make("CartPole-v1")


@register_task("mountain_car", gamma=1.0, book="Example 10.1",
               features=lambda env: TileCoding(CAR_LOW, CAR_HIGH, tiles=8, tilings=8),
               tabular=lambda env: Binning(env, CAR_LOW, CAR_HIGH, 20))
def mountain_car(max_steps=2000):
    """MountainCar-v0 with a longer time limit than the default of 200, which hides the goal from beginners."""
    return _make("MountainCar-v0", max_episode_steps=max_steps)


ACROBOT = np.array([1.0, 1.0, 1.0, 1.0, 4 * np.pi, 9 * np.pi])


@register_task("acrobot", gamma=1.0, book="first edition, §11.3",
               features=lambda env: Fourier(-ACROBOT, ACROBOT, order=3, coupling=2),
               tabular=lambda env: Binning(env, -ACROBOT, ACROBOT, (4, 4, 4, 4, 5, 5)))
def acrobot():
    """Acrobot-v1: swing the tip above the bar, -1 per step."""
    return _make("Acrobot-v1")


@register_task("lunar_lander", gamma=0.99)
def lunar_lander():
    """LunarLander-v3; needs the extra gymnasium[box2d]."""
    return _make("LunarLander-v3")


# --- continuous actions ----------------------------------------------------------------------------------------

PENDULUM = np.array([1.0, 1.0, 8.0])


@register_task("pendulum", gamma=0.99, features=lambda env: Fourier(-PENDULUM, PENDULUM, order=3))
def pendulum():
    """Pendulum-v1: swing up with bounded torque; good policies return about -150."""
    return _make("Pendulum-v1")


@register_task("pendulum_discrete", gamma=0.99, features=lambda env: Fourier(-PENDULUM, PENDULUM, order=3),
               tabular=lambda env: Binning(env, -PENDULUM, PENDULUM, (12, 12, 12)))
def pendulum_discrete(n_actions=5):
    """Pendulum-v1 with a few torque levels, for methods that need a finite action set."""
    return DiscreteActions(pendulum(), n_actions)


@register_task("mountain_car_continuous", gamma=0.99,
               features=lambda env: TileCoding(CAR_LOW, CAR_HIGH, tiles=8, tilings=8))
def mountain_car_continuous():
    """MountainCarContinuous-v0: +100 at the goal minus an action cost, so doing nothing is a local optimum."""
    return _make("MountainCarContinuous-v0")
