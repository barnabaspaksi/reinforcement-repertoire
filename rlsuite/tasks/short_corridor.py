"""Short corridor with switched actions (S&B Example 13.1)."""

import numpy as np

from ..approach_utils.features import Table
from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule


@register_task("short_corridor", gamma=1.0, book="Example 13.1", max_steps=1000,
               features=lambda env: Table(np.ones((4, 1))))
def short_corridor():
    """Three states that look alike; the best policy is stochastic, right with probability about 0.59, value -11.6."""

    def rule(s, a):
        right = bool(a) != (s == 1)  # the actions are reversed in the second state
        return [(1.0, s + 1 if right else max(s - 1, 0), -1.0)]

    return MDPEnv(mdp_from_rule(4, 2, rule, terminal=[3], start=0))
