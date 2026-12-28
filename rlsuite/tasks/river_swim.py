"""RiverSwim (Strehl & Littman, 2008): a small test of directed exploration."""

from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule

LEFT, RIGHT = 0, 1


@register_task("river_swim", gamma=0.95, book="Strehl & Littman (2008)", continuing=True)
def river_swim(n=6):
    """Swim against the current to a reward of 1, or drift to a reward of 0.005. Rewards are scaled to [0, 1]."""

    def rule(s, a):
        if a == LEFT:
            return [(1.0, max(s - 1, 0), 0.005 if s == 0 else 0.0)]
        if s == 0:
            return [(0.4, 0, 0.0), (0.6, 1, 0.0)]
        if s == n - 1:
            return [(0.4, s - 1, 1.0), (0.6, s, 1.0)]
        return [(0.05, s - 1, 0.0), (0.6, s, 0.0), (0.35, s + 1, 0.0)]

    return MDPEnv(mdp_from_rule(n, 2, rule, gamma=0.95, start=0))
