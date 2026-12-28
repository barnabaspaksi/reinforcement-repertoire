"""Access-control queuing task (S&B Example 10.2)."""

import numpy as np
from scipy.stats import binom

from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule

REJECT, ACCEPT = 0, 1


@register_task("access_control", gamma=1.0, book="Example 10.2", continuing=True)
def access_control(n_servers=10, rewards=(1.0, 2.0, 4.0, 8.0), p_free=0.06):
    """Accept or reject the customer at the head of the queue. State = free servers * 4 + priority index.

    An accepted customer pays at once and occupies a server; each busy server becomes free with probability p_free.
    The optimal reward rate of this model is 2.748 per step (algorithm "relative_value_iteration").
    """
    m = len(rewards)

    def rule(s, a):
        free, k = divmod(s, m)
        accepted = a == ACCEPT and free > 0
        free -= accepted
        busy = n_servers - free
        for released, p in enumerate(binom.pmf(np.arange(busy + 1), busy, p_free)):
            for k2 in range(m):
                yield p / m, (free + released) * m + k2, rewards[k] if accepted else 0.0

    start = np.zeros((n_servers + 1) * m)
    start[-m:] = 1.0 / m
    return MDPEnv(mdp_from_rule(len(start), 2, rule, start=start))
