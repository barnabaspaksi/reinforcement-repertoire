"""SMDP Q-learning over options.

Book:         S&B §17.2.
Rule:         Run option o from S until it terminates in S' after k steps with discounted reward R_o:
              Q(S,o) <- Q(S,o) + alpha [R_o + gamma^k max_{o'} Q(S',o') - Q(S,o)].
Convergence:  To the optimal values over the given options, under the conditions of Q-learning, since an MDP with
              fixed options is a semi-MDP (Bradtke & Duff, 1995; Parr, 1998; Sutton, Precup & Singh, 1999).
Cost:         One update per option executed, O(number of options).
Pitfalls:     The optimum is relative to the option set; without primitive actions it may be suboptimal in the MDP.
              Badly chosen options slow learning down. Nothing is learned inside an option, see
              intra_option_q_learning.py. With gamma = 1 there is no incentive for short options except rewards.
Use when:     Subgoals or skills are known: faster exploration and planning over long horizons.
Beyond S&B:   Option-critic (Bacon et al., 2017) learns the options. Reward machines (Toro Icarte et al., 2018)
              induce options from an automaton. Semi-Markov problems: Bertsekas, DPOC Vol. II.
"""

import numpy as np

from ...approach_utils.online import OnlineAgent, _discrete
from ...approach_utils.options import primitive_options
from ...approach_utils.policies import epsilon_greedy, sample
from ...approach_utils.schedules import as_schedule
from ...core.registry import register


@register("smdp_q_learning", book="17.2", kind="control", needs=("discrete",),
          tags=("options", "hierarchical", "off-policy"))
class SMDPQLearning(OnlineAgent):
    """`options` is a list of `Option`; the default is the set of primitive actions."""

    def __init__(self, n_states, n_actions, *, options=None, gamma=1.0, alpha=0.1, epsilon=0.1, interrupt=False,
                 seed=None):
        super().__init__(gamma=gamma, seed=seed)
        self.interrupt, self._running = interrupt, None
        self.options = options or primitive_options(n_actions)
        self.alpha, self.epsilon = as_schedule(alpha), as_schedule(epsilon)
        self.Q = np.zeros((n_states, len(self.options)))
        self.N = np.zeros_like(self.Q, np.int64)
        for s in range(n_states):  # unavailable options are never chosen and never enter a maximum
            self.Q[s, [not o.initiation(s) for o in self.options]] = -np.inf

    @classmethod
    def for_env(cls, env, **kwargs):
        return cls(_discrete(env.observation_space, "observation"), _discrete(env.action_space, "action"), **kwargs)

    def _encode(self, obs):
        return int(obs)

    def _begin(self):
        self._o = None

    def _choose(self, s, epsilon) -> int:
        available = np.flatnonzero(self.Q[s] > -np.inf)
        return int(available[sample(epsilon_greedy(self.Q[s, available], epsilon), self.rng)])

    def _select(self, s, obs):
        if self._o is None:
            self._o, self._s0, self._R, self._discount = self._choose(s, self.epsilon(self.episode)), s, 0.0, 1.0
        return self.options[self._o].policy(s)

    def _update(self, s, a, r, s2, a2, done):
        self._R += self._discount * r
        self._discount *= self.gamma
        if done or self.rng.random() < self.options[self._o].termination(s2):
            self._learn_option(s2, done)

    def _learn_option(self, s2, done):
        s, o = self._s0, self._o
        self.N[s, o] += 1
        target = self._R + (0.0 if done else self._discount * self.Q[s2].max())
        self.Q[s, o] += self.alpha(int(self.N[s, o])) * (target - self.Q[s, o])
        self._o = None

    def reset(self):
        self._running = None

    def act(self, obs):
        """Greedy over options. A chosen option runs until it terminates, unless `interrupt` is set: then the choice
        is made afresh at every step, which never hurts if Q is accurate (§17.2), but can loop if it is not."""
        s = int(obs)
        o = self._running
        if o is None or self.interrupt or self.rng.random() < self.options[o].termination(s):
            self._running = o = self._choose(s, 0.0)
        return self.options[o].policy(s)
