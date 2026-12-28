"""Gambler's problem (S&B Example 4.3)."""

from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule


@register_task("gambler", gamma=1.0, book="Example 4.3", max_steps=1000)
def gambler(p_heads=0.4, goal=100):
    """Stake capital on coin flips to reach the goal. Action a stakes min(a+1, s, goal-s).

    Stakes are clipped to what is legal, so all states share one action set. A stake of zero is excluded: it
    would only add improper policies, which never terminate.
    """

    def rule(s, a):
        stake = min(a + 1, s, goal - s)
        yield p_heads, s + stake, float(s + stake == goal)
        yield 1.0 - p_heads, s - stake, 0.0

    return MDPEnv(mdp_from_rule(goal + 1, goal // 2, rule, terminal=(0, goal)))
