"""Monte Carlo tree search with UCB selection (UCT).

Book:         S&B §8.11.
Rule:         Repeat from the current state: descend by argmax Q + c sqrt(ln N(s) / N(s,a)); add one node; estimate
              it by a rollout or `leaf_value`; back the return up the path. Play the most visited root action.
Convergence:  The root choice converges to the optimal action as simulations grow (Kocsis & Szepesvari, 2006).
              The UCB1 bonus is not strictly justified, since child values drift; the corrected analysis uses
              polynomial bonuses (Shah et al., 2020). Worst cases need super-exponential time (Coquelin &
              Munos, 2007).
Cost:         n_sims * (tree depth + rollout length) simulated steps per decision.
Pitfalls:     c must match the return scale; here Q is normalised to [0, 1] by the range seen in the search.
              Traps that lose by a narrow line are found late. Nodes are keyed by observation after each
              action, so continuous stochastic outcomes give a tree of width n_sims and depth one (progressive
              widening is the usual cure).
Use when:     Large discrete problems with a good simulator and time to deliberate.
Beyond S&B:   AlphaZero (Silver et al., 2018) replaces the bonus by c P(s,a) sqrt(N)/(1+N(s,a)) and the rollout by a
              network; `prior` and `leaf_value` are the hooks for that. Grill et al. (2020) read it as
              regularised policy optimisation; Bertsekas (2022) as approximate multistep lookahead. POMCP
              (Silver & Veness, 2010) extends it to POMDPs by keying nodes on histories.
"""

import numpy as np

from ...approach_utils.policies import UniformPolicy, argmax, sample
from ...approach_utils.simulators import make_simulator
from ...core.agent import ActingAgent
from ...core.registry import register


def _key(obs):
    return obs.tobytes() if isinstance(obs, np.ndarray) else obs


class _Node:
    __slots__ = ("N", "Q", "children", "prior")

    def __init__(self, n_actions, prior):
        self.N, self.Q = np.zeros(n_actions, np.int64), np.zeros(n_actions)
        self.children, self.prior = {}, prior


@register("mcts", book="8.11", kind="control", needs=("simulator",), tags=("planning", "decision-time", "games"))
class MCTS(ActingAgent):
    """`leaf_value(obs)` replaces rollouts; `prior(obs)` (action probabilities) switches UCT to PUCT."""

    def __init__(self, simulator, *, gamma=1.0, n_sims=200, c=1.4, rollout_depth=100, base=None,
                 leaf_value=None, prior=None, seed=None):
        self.sim, self.gamma, self.n_sims, self.c = simulator, gamma, n_sims, c
        self.base = base or UniformPolicy(simulator.n_actions)
        self.rollout_depth, self.leaf_value, self.prior = rollout_depth, leaf_value, prior
        self.rng = np.random.default_rng(seed)

    @classmethod
    def for_env(cls, env, *, seed=None, **kwargs):
        return cls(make_simulator(env, np.random.default_rng(seed)), seed=seed, **kwargs)

    def _new_node(self, obs):
        return _Node(self.sim.n_actions, None if self.prior is None else np.asarray(self.prior(obs), float))

    def _score(self, node):
        q = (node.Q - self._lo) / (self._hi - self._lo) if self._hi > self._lo else np.zeros_like(node.Q)
        n = node.N.sum()
        if node.prior is not None:
            return q + self.c * node.prior * np.sqrt(n) / (1 + node.N)
        if (node.N == 0).any():
            return np.where(node.N == 0, np.inf, -np.inf)
        return q + self.c * np.sqrt(np.log(n) / node.N)

    def _evaluate(self, state, obs):
        if self.leaf_value is not None:
            return float(self.leaf_value(obs))
        G, discount = 0.0, 1.0
        for _ in range(self.rollout_depth):
            state, obs, r, done = self.sim.step(state, sample(self.base.probs(obs), self.rng))
            G += discount * r
            discount *= self.gamma
            if done:
                break
        return G

    def search(self, obs) -> _Node:
        root = self._new_node(obs)
        self._lo, self._hi = np.inf, -np.inf
        for _ in range(self.n_sims):
            state, node, path, done = self.sim.root(obs), root, [], False
            while not done:
                a = argmax(self._score(node), self.rng)
                state, o, r, done = self.sim.step(state, a)
                path.append((node, a, r))
                child = node.children.get((a, _key(o)))
                if child is None:
                    break
                node = child
            G = 0.0
            if not done:
                node.children[a, _key(o)] = self._new_node(o)
                G = self._evaluate(state, o)
            for node, a, r in reversed(path):
                G = r + self.gamma * G
                node.N[a] += 1
                node.Q[a] += (G - node.Q[a]) / node.N[a]
                self._lo, self._hi = min(self._lo, node.Q[a]), max(self._hi, node.Q[a])
        return root

    def act(self, obs):
        return argmax(self.search(obs).N, self.rng)
