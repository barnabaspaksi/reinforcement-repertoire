"""Real-time dynamic programming (RTDP).

Book:         S&B §8.7.
Rule:         At each visited state: V(s) <- max_a [r(s,a) + gamma sum_s' p(s'|s,a) V(s')], then act greedily.
Convergence:  For stochastic optimal path problems with V_0 >= v* (admissible optimism), at least one proper
              policy and infinite cost of improper ones, greedy trials converge with probability one to
              optimal values on all relevant states, without ever visiting many irrelevant ones (Barto,
              Bradtke & Singh, 1995). Discounted problems need the same optimism.
Cost:         O(b A) per real step.
Pitfalls:     If V_0 is not optimistic, greedy trials can settle on a suboptimal policy. Convergence near the end
              is slow because unlikely states are seldom visited. Set `v0` to an upper bound; 0 is one when
              all rewards are nonpositive.
Use when:     Known model, given start states, and a small relevant part of a large state space.
Beyond S&B:   LRTA* (Korf, 1990) is the deterministic case. Labeled RTDP (Bonet & Geffner, 2003) adds a stopping
              test; bounded variants keep a lower bound too. Bertsekas & Tsitsiklis (1996), on-line VI.
"""

import numpy as np

from ...approach_utils.online import OnlineAgent
from ...approach_utils.policies import argmax
from ...core.mdp import mdp_from_env
from ...core.registry import register


@register("rtdp", book="8.7", kind="control", needs=("model",), tags=("planning", "on-policy", "optimism"))
class RTDP(OnlineAgent):
    def __init__(self, mdp, *, v0=0.0, seed=None):
        super().__init__(gamma=mdp.gamma, seed=seed)
        self.mdp = mdp
        self.V = np.where(mdp.terminal, 0.0, float(v0))
        self.visited = np.zeros(mdp.n_states, bool)

    @classmethod
    def for_env(cls, env, *, gamma=None, **kwargs):
        return cls(mdp_from_env(env, gamma), **kwargs)

    def _encode(self, obs):
        return int(obs)

    def _select(self, s, obs):
        q = self.mdp.q_state(s, self.V)
        self.V[s], self.visited[s] = q.max(), True
        return argmax(q, self.rng)

    def _update(self, s, a, r, s2, a2, done):
        """All learning happens in `_select`; the sampled reward is not needed since the model is known."""

    def act(self, obs):
        return argmax(self.mdp.q_state(int(obs), self.V), self.rng)
