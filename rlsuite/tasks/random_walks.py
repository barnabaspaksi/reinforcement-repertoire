"""Random walks for prediction: 5 states (S&B Example 6.2), 19 states (Example 7.1), 1000 states (Example 9.1)."""

import numpy as np

from ..approach_utils.features import Aggregation
from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule


def random_walk_mdp(n, left_reward=0.0, right_reward=1.0, jump=1):
    """States 1..n between two terminal states. Action 0 (1) moves 1..jump states to the left (right), uniformly;
    the uniform policy gives the walk of the book."""

    def rule(s, a):
        for k in range(1, jump + 1):
            s2 = min(max(s + (k if a else -k), 0), n + 1)
            yield 1.0 / jump, s2, left_reward if s2 == 0 else right_reward if s2 == n + 1 else 0.0

    return mdp_from_rule(n + 2, 2, rule, terminal=(0, n + 1), start=(n + 1) // 2)


@register_task("random_walk", book="Example 6.2")
def random_walk(n=5):
    """Symmetric walk with reward +1 at the right end; v(s) = s/(n+1)."""
    return MDPEnv(random_walk_mdp(n))


@register_task("random_walk_19", book="Example 7.1")
def random_walk_19():
    """19-state walk with rewards -1 and +1 at the ends, used to compare n and lambda."""
    return MDPEnv(random_walk_mdp(19, left_reward=-1.0))


def _groups(s, size=100, n=10):
    return int(np.clip((s - 1) // size, 0, n - 1))


@register_task("random_walk_1000", book="Example 9.1", features=lambda env: Aggregation(_groups, 10))
def random_walk_1000():
    """1000-state walk with jumps of up to 100; features aggregate states into 10 groups of 100."""
    return MDPEnv(random_walk_mdp(1000, left_reward=-1.0, jump=100))
