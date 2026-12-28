"""Recycling robot (S&B Example 3.3)."""

from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule

HIGH, LOW = 0, 1
SEARCH, WAIT, RECHARGE = 0, 1, 2


@register_task("recycling_robot", gamma=0.9, book="Example 3.3", continuing=True)
def recycling_robot(alpha=0.9, beta=0.6, r_search=2.0, r_wait=1.0):
    """Two battery levels; search, wait or recharge. Recharging at a high level does nothing."""

    def rule(s, a):
        if a == SEARCH:
            if s == HIGH:
                return [(alpha, HIGH, r_search), (1 - alpha, LOW, r_search)]
            return [(beta, LOW, r_search), (1 - beta, HIGH, -3.0)]
        return [(1.0, s, r_wait)] if a == WAIT else [(1.0, HIGH, 0.0)]

    return MDPEnv(mdp_from_rule(2, 3, rule, gamma=0.9))
