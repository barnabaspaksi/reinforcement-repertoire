"""Greedy selection with optimistic initial values.

Book:         S&B §2.6.
Rule:         Q_1(a) = q0 above any plausible reward, then act greedily with a constant step size. Every pull
              disappoints, so all arms are tried before the values settle.
Convergence:  None in general. Exploration is transient: once optimism has decayed the agent is greedy and
              can lock onto a suboptimal arm for ever.
Cost:         O(k) per play and no exploration parameter besides q0.
Pitfalls:     With alpha="1/n" the first reward erases q0 completely, so use a constant alpha. It cannot react
              to later changes of the task, and q0 must match the reward scale.
Use when:     Stationary, short problems with a known reward range; also as cheap exploration in tabular
              control (the `q0` argument of the tabular agents).
Beyond S&B:   Optimism becomes a guarantee when the bonus shrinks at the right rate: UCB1 (Auer et al.,
              2002), R-max (Brafman & Tennenholtz, 2002) and Q-learning with UCB bonuses (Jin et al., 2018).
              Even-Dar & Mansour (2001) show that suitably optimistic Q-learning is near optimal.
"""

from ...core.registry import register
from .epsilon_greedy import EpsilonGreedyBandit


@register("optimistic_greedy_bandit", book="2.6", kind="bandit", tags=("action-value", "optimism"))
class OptimisticGreedyBandit(EpsilonGreedyBandit):
    def __init__(self, k, *, q0=5.0, alpha=0.1, seed=None):
        super().__init__(k, epsilon=0.0, alpha=alpha, q0=q0, seed=seed)
