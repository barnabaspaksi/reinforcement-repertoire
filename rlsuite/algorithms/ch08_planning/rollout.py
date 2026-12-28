"""Rollout: one-step lookahead with Monte Carlo evaluation of a base policy.

Book:         S&B §8.10.
Rule:         For each action a, simulate `n_sims` trajectories that start with a and then follow the base
              policy; play the action with the best average return.
Convergence:  With exact evaluation the rollout policy is at least as good as the base policy: it is one step of
              policy iteration (policy improvement theorem). It does not converge to optimality on its own.
Cost:         n_actions * n_sims * horizon simulated steps per decision; trivially parallel.
Pitfalls:     Sampling error in close comparisons can lose the improvement guarantee. Common random numbers
              reduce it, as does spending simulations by a bandit rule. A truncated horizon needs a terminal
              value, see adp/lookahead_rollout.py.
Use when:     A simulator and a reasonable heuristic exist; often a large gain for almost no design effort.
Beyond S&B:   Tesauro & Galperin (1997) for backgammon. Bertsekas (2020) makes rollout central: improvement
              guarantees under sequential consistency, constrained and multiagent forms, and its reading as
              a Newton step, which explains the size of the gain. See adp/multiagent_rollout.py.
"""

import numpy as np

from ...approach_utils.policies import UniformPolicy, argmax, sample
from ...approach_utils.simulators import make_simulator
from ...core.agent import ActingAgent
from ...core.registry import register


@register("rollout", book="8.10", kind="control", needs=("simulator",), tags=("planning", "decision-time"))
class Rollout(ActingAgent):
    """`base` has `probs(obs)`. The agent must act in the environment it was built for (see simulators.py)."""

    def __init__(self, simulator, *, base=None, gamma=1.0, n_sims=20, horizon=200, seed=None):
        self.sim, self.base = simulator, base or UniformPolicy(simulator.n_actions)
        self.gamma, self.n_sims, self.horizon = gamma, n_sims, horizon
        self.rng = np.random.default_rng(seed)

    @classmethod
    def for_env(cls, env, *, seed=None, policy=None, **kwargs):
        return cls(make_simulator(env, np.random.default_rng(seed)), seed=seed, base=policy, **kwargs)

    def simulate(self, obs, a) -> float:
        state, G, discount = self.sim.root(obs), 0.0, 1.0
        for _ in range(self.horizon):
            state, o, r, done = self.sim.step(state, a)
            G += discount * r
            discount *= self.gamma
            if done:
                break
            a = sample(self.base.probs(o), self.rng)
        return G

    def q(self, obs) -> np.ndarray:
        return np.array([np.mean([self.simulate(obs, a) for _ in range(self.n_sims)])
                         for a in range(self.sim.n_actions)])

    def act(self, obs):
        return argmax(self.q(obs), self.rng)
