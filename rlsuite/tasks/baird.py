"""Baird's counterexample (S&B §11.2)."""

import numpy as np

from ..approach_utils.features import Table
from ..approach_utils.policies import FunctionPolicy
from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule

DASHED, SOLID = 0, 1
FEATURES = np.zeros((7, 8))
FEATURES[np.arange(6), np.arange(6)], FEATURES[:6, 7] = 2.0, 1.0
FEATURES[6, 6], FEATURES[6, 7] = 1.0, 2.0


@register_task("baird", gamma=0.99, book="§11.2", continuing=True,
               features=lambda env: Table(FEATURES),
               policy=lambda env: FunctionPolicy(lambda obs: [0.0, 1.0]),
               behavior=lambda env: FunctionPolicy(lambda obs: [6 / 7, 1 / 7]),
               hints={"w0": (1, 1, 1, 1, 1, 1, 10, 1)})
def baird():
    """Seven-state star with zero rewards, on which off-policy semi-gradient TD diverges."""

    def rule(s, a):
        return [(1.0, 6, 0.0)] if a == SOLID else [(1 / 6, s2, 0.0) for s2 in range(6)]

    return MDPEnv(mdp_from_rule(7, 2, rule, gamma=0.99))
