"""Finite MDPs as arrays (S&B Ch. 3), usable as a model by planners and as an environment by learners.

    P[s, a, s'] = Pr(S'=s' | S=s, A=a)          R[s, a, s'] = E[R | s, a, s']

Rows of P sum to one. `terminal[s]` marks states whose value is zero by definition, so
q(s,a) = r(s,a) + gamma * sum_{s' nonterminal} P[s,a,s'] v(s').

Storage is dense, O(S^2 A), which suits exact methods up to a few thousand states. A POMDP is this object
plus an observation kernel O[s', a, o]; a product with an automaton is another TabularMDP.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np


@dataclass
class TabularMDP:
    P: np.ndarray
    R: np.ndarray
    terminal: np.ndarray
    gamma: float = 1.0
    start: np.ndarray | None = None  # initial distribution; uniform over nonterminal states by default
    r: np.ndarray = field(init=False, repr=False)  # expected reward r(s, a)
    P_cont: np.ndarray = field(init=False, repr=False)  # P with transitions into terminal states removed

    def __post_init__(self):
        self.P, self.R = np.asarray(self.P, float), np.asarray(self.R, float)
        self.terminal = np.asarray(self.terminal, bool)
        if self.P.ndim != 3 or self.P.shape[0] != self.P.shape[2] or self.R.shape != self.P.shape:
            raise ValueError(f"P and R must both have shape (S, A, S), got {self.P.shape} and {self.R.shape}")
        live = ~self.terminal
        if not np.allclose(self.P[live].sum(-1), 1.0) or (self.P < 0).any():
            raise ValueError("each row P[s, a] of a nonterminal state must be a probability distribution")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.r = np.einsum("ijk,ijk->ij", self.P, self.R)
        self.r[self.terminal] = 0.0
        self.P_cont = self.P * live[None, None, :]
        self.P_cont[self.terminal] = 0.0
        if self.start is None:
            self.start = live / live.sum()
        self.start = np.asarray(self.start, float)
        self._cdf = None

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]

    def q_from_v(self, v: np.ndarray) -> np.ndarray:
        """One-step lookahead: the right-hand side of the Bellman equations, for all (s, a)."""
        return self.r + self.gamma * self.P_cont @ v

    def q_state(self, s: int, v: np.ndarray) -> np.ndarray:
        """The same lookahead for a single state."""
        return self.r[s] + self.gamma * self.P_cont[s] @ v

    def under_policy(self, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(P_pi, r_pi) with P_pi restricted to nonterminal successors, so v_pi = r_pi + gamma P_pi v_pi."""
        return np.einsum("sa,sak->sk", policy, self.P_cont), np.einsum("sa,sa->s", policy, self.r)

    def evaluate(self, policy: np.ndarray) -> np.ndarray:
        """Exact v_pi by a linear solve. Needs gamma < 1 or a proper policy (one that surely terminates)."""
        P, r = self.under_policy(policy)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * P, r)

    def stationary(self, policy: np.ndarray) -> np.ndarray:
        """On-policy distribution mu (S&B §9.2): time spent in each nonterminal state, restarting from `start`."""
        P, _ = self.under_policy(policy)
        P = P + np.outer(1.0 - P.sum(1), self.start)
        P[self.terminal] = self.start
        n = self.n_states
        A = np.vstack([P.T - np.eye(n), np.ones(n)])
        mu = np.linalg.lstsq(A, np.append(np.zeros(n), 1.0), rcond=None)[0]
        mu = np.where(self.terminal, 0.0, np.clip(mu, 0.0, None))
        return mu / mu.sum()

    def sample(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        """Draw (s', E[r | s,a,s'], terminated): the generative model used by sample-based planners."""
        if self._cdf is None:
            self._cdf = np.cumsum(self.P, axis=-1)
        s2 = min(int(np.searchsorted(self._cdf[s, a], rng.random(), side="right")), self.n_states - 1)
        return s2, float(self.R[s, a, s2]), bool(self.terminal[s2])


def greedy_policy(q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Deterministic greedy policy as a (S, A) matrix. Ties go to the lowest index, so it is stable."""
    best = np.argmax(q >= q.max(-1, keepdims=True) - tol, axis=-1)
    return np.eye(q.shape[1])[best]


class MDPEnv(gym.Env):
    """Simulate a `TabularMDP`. `reset(options={"state": s})` starts from a chosen state.

    `reward_sampler(s, a, s2, rng)` optionally replaces the expected reward by a random one.
    """

    metadata = {"render_modes": []}

    def __init__(self, mdp: TabularMDP, *, reward_sampler: Callable | None = None):
        self.mdp = mdp
        self.reward_sampler = reward_sampler
        self.observation_space = gym.spaces.Discrete(mdp.n_states)
        self.action_space = gym.spaces.Discrete(mdp.n_actions)
        self.s = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state = (options or {}).get("state")
        self.s = int(self.np_random.choice(self.mdp.n_states, p=self.mdp.start) if state is None else state)
        return self.s, {}

    def step(self, action):
        s, a = self.s, int(action)
        self.s, reward, terminated = self.mdp.sample(s, a, self.np_random)
        if self.reward_sampler is not None:
            reward = float(self.reward_sampler(s, a, self.s, self.np_random))
        return self.s, reward, terminated, False, {}


def mdp_from_env(env: gym.Env, gamma: float | None = None) -> TabularMDP:
    """Read the model from an environment: a `.mdp` attribute, or Gymnasium's toy-text `.P` dictionary."""
    base = env.unwrapped
    if isinstance(getattr(base, "mdp", None), TabularMDP):
        m = base.mdp
        return m if gamma is None or gamma == m.gamma else TabularMDP(m.P, m.R, m.terminal, gamma, m.start)
    if not hasattr(base, "P"):
        raise ValueError(f"{base} exposes no tabular model; use a model-free algorithm or provide `.mdp`")
    if env.observation_space != base.observation_space:
        raise ValueError("the wrappers change the state space, so the model of the base environment does not apply")

    nS, nA = int(base.observation_space.n), int(base.action_space.n)
    outcomes = [(s, a, p, s2, float(rew), done)
                for s in range(nS) for a in range(nA) for p, s2, rew, done in base.P[s][a]]
    # In toy-text, termination belongs to transitions. If every transition into s2 terminates, s2 itself is
    # terminal. Otherwise those transitions are redirected to one extra absorbing state.
    ends = {s2 for *_, s2, _, done in outcomes if done}
    mixed = {s2 for s, _, _, s2, _, done in outcomes if not done and s2 in ends and s != s2}
    n = nS + bool(mixed)
    P, PR, terminal = np.zeros((n, nA, n)), np.zeros((n, nA, n)), np.zeros(n, bool)
    terminal[list(ends - mixed)] = True
    if mixed:
        terminal[nS] = True
    for s, a, p, s2, rew, done in outcomes:
        target = nS if done and s2 in mixed else s2
        P[s, a, target] += p
        PR[s, a, target] += p * rew
    R = np.divide(PR, P, out=np.zeros_like(PR), where=P > 0)
    start = getattr(base, "initial_state_distrib", None)
    if start is not None:
        start = np.append(start, np.zeros(n - nS))
    return TabularMDP(P, R, terminal, 1.0 if gamma is None else gamma, start)
