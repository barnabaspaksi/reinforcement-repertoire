"""Multiagent rollout: optimise one component of the action at a time.

Book:         Extends S&B §8.10. Source: Bertsekas (2020, 2021).
Rule:         For an action a = (a_1, ..., a_m): for i = 1..m choose a_i to maximise the rollout value, with the
              components before i fixed at their new values and those after i given by the base policy.
Convergence:  Keeps the improvement property of ordinary rollout: with exact evaluation the resulting policy is at
              least as good as the base policy. Repeated, it converges to an agent-by-agent optimal policy, which
              need not be the joint optimum.
Cost:         sum_i n_i rollouts per decision in place of prod_i n_i: linear instead of exponential in m.
Pitfalls:     It can miss improvements that need several components to change together. The order of the components
              matters. The base policy must be deterministic, or sampled once per decision as here.
Use when:     Action spaces with product structure: fleets, robots, scheduling, multi-dimensional controls.
Beyond S&B:   The proof splits one decision into m successive ones with a simpler control space and an enlarged state,
              a reformulation that applies to any DP or RL method.
"""

import numpy as np

from ...approach_utils.policies import argmax, sample
from ...core.registry import register
from ..ch08_planning.rollout import Rollout


@register("multiagent_rollout", book="ext 8.10", kind="control", needs=("simulator",),
          tags=("bertsekas", "planning", "decision-time", "multiagent"))
class MultiagentRollout(Rollout):
    """`components` = (n_1, ..., n_m); the joint action is their index in row-major order."""

    def __init__(self, simulator, *, components=None, **kwargs):
        super().__init__(simulator, **kwargs)
        self.components = tuple(components or (simulator.n_actions,))
        if np.prod(self.components) != simulator.n_actions:
            raise ValueError("the product of the components must equal the number of actions")

    @classmethod
    def for_env(cls, env, *, components=None, **kwargs):
        components = components or getattr(env.unwrapped, "action_components", None)
        return super().for_env(env, components=components, **kwargs)

    def act(self, obs):
        parts = list(np.unravel_index(sample(self.base.probs(obs), self.rng), self.components))
        for i, n in enumerate(self.components):
            q = np.empty(n)
            for a in range(n):
                parts[i] = a
                joint = int(np.ravel_multi_index(parts, self.components))
                q[a] = np.mean([self.simulate(obs, joint) for _ in range(self.n_sims)])
            parts[i] = argmax(q, self.rng)
        return int(np.ravel_multi_index(parts, self.components))
