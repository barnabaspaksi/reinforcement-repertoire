"""Two minimal examples: infinite variance (S&B Example 5.5) and maximisation bias (Example 6.7)."""

from ..approach_utils.policies import FunctionPolicy, UniformPolicy
from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule


@register_task("infinite_variance", book="Example 5.5",
               policy=lambda env: FunctionPolicy(lambda obs: [1.0, 0.0]), behavior=lambda env: UniformPolicy(2))
def infinite_variance():
    """One state; v = 1 for the target policy, yet ordinary importance sampling has infinite variance."""

    def rule(s, a):
        return [(0.9, 0, 0.0), (0.1, 1, 1.0)] if a == 0 else [(1.0, 1, 0.0)]

    return MDPEnv(mdp_from_rule(2, 2, rule, terminal=[1], start=0))


class _BiasReward:
    def __init__(self, mean):
        self.mean = mean

    def __call__(self, s, a, s2, rng):
        return rng.normal(self.mean, 1.0) if s == 1 else 0.0


@register_task("maximization_bias", book="Example 6.7")
def maximization_bias(n_actions=10, mean=-0.1):
    """From A, action 0 leads to B, whose actions all pay N(mean, 1); every other action ends with reward 0.

    The book gives A only two actions. With a common action set the wrong choice is one of `n_actions` here.
    """

    def rule(s, a):
        return [(1.0, 2, mean)] if s == 1 else [(1.0, 1 if a == 0 else 2, 0.0)]

    return MDPEnv(mdp_from_rule(3, n_actions, rule, terminal=[2], start=0), reward_sampler=_BiasReward(mean))
