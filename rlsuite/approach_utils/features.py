"""Feature maps x(s) for linear function approximation (S&B §9.5).

The features fix what linear methods can represent and how fast they learn. The speed is governed by the
spread of eigenvalues of E[x x'], so correlated or badly scaled features make every SGD method slow.
A rule of thumb for the step size is alpha = 1 / (tau E[x'x]), which learns in about tau visits (S&B eq. 9.19).

    OneHot            tabular case; every linear method with OneHot is its tabular counterpart.
    Aggregation       piecewise constant (§9.3). A contraction in sup norm, so even off-policy bootstrapping
                      stays stable (Gordon, 1995; Bertsekas 2019, Ch. 6).
    Polynomial        global and badly conditioned; rarely a good choice online (§9.5.1).
    Fourier           global cosine basis; strong in low dimension, rings at discontinuities (§9.5.2).
    CoarseCoding      binary receptive fields; their width sets the initial generalisation (§9.5.3).
    TileCoding        binary with a constant number of active features, so alpha is easy to set (§9.5.4).
    RBF               smooth coarse coding; more tuning, seldom better (§9.5.5).
    Identity          the raw observation vector, optionally with a bias term.
    Table             an arbitrary given matrix; used by counterexamples such as Baird's.

`feature_map.n` is the dimension and calling the map returns a dense vector.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Protocol

import gymnasium as gym
import numpy as np


class FeatureMap(Protocol):
    n: int

    def __call__(self, obs) -> np.ndarray: ...


class OneHot:
    def __init__(self, n: int):
        self.n, self._eye = n, np.eye(n)

    def __call__(self, obs):
        return self._eye[int(obs)]


class Identity:
    """The observation vector itself, with a constant 1 appended if `bias`."""

    def __init__(self, n: int, bias: bool = True):
        self.n, self.bias = n + bias, bias

    def __call__(self, obs):
        x = np.asarray(obs, float).reshape(-1)
        return np.append(x, 1.0) if self.bias else x


class Table:
    """Row `s` of the matrix `X` is the feature vector of state `s`."""

    def __init__(self, X):
        self.X = np.asarray(X, float)
        self.n = self.X.shape[1]

    def __call__(self, obs):
        return self.X[int(obs)]


class Aggregation:
    """One feature per group; `group(obs)` returns the group index."""

    def __init__(self, group: Callable[[object], int], n: int):
        self.group, self.n, self._eye = group, n, np.eye(n)

    def __call__(self, obs):
        return self._eye[self.group(obs)]


class _Scaled:
    """Base for maps on a box: rescales observations to the unit cube and clips to it."""

    def __init__(self, low, high):
        self.low = np.atleast_1d(np.asarray(low, float))
        self.high = np.atleast_1d(np.asarray(high, float))
        if not (np.isfinite(self.low).all() and np.isfinite(self.high).all()):
            raise ValueError("features on a box need finite bounds; pass low and high explicitly")
        self.dim = len(self.low)

    def unit(self, obs) -> np.ndarray:
        x = np.atleast_1d(np.asarray(obs, float))
        return np.clip((x - self.low) / (self.high - self.low), 0.0, 1.0)


def _exponents(dim: int, order: int, coupling: int | None) -> np.ndarray:
    """All integer vectors in {0..order}^dim with at most `coupling` nonzero entries."""
    grid = itertools.product(range(order + 1), repeat=dim)
    return np.array([c for c in grid if coupling is None or np.count_nonzero(c) <= coupling], float)


class Polynomial(_Scaled):
    def __init__(self, low, high, order: int = 3, coupling: int | None = None):
        super().__init__(low, high)
        self.c = _exponents(self.dim, order, coupling)
        self.n = len(self.c)

    def __call__(self, obs):
        return np.prod(self.unit(obs) ** self.c, axis=1)


class Fourier(_Scaled):
    """x_i(s) = cos(pi c_i's). `scaled` multiplies x_i by 1/sqrt(||c_i||), which is equivalent to the
    per-feature step sizes alpha / ||c_i|| recommended by Konidaris et al. (2011) and S&B §9.5.2."""

    def __init__(self, low, high, order: int = 3, coupling: int | None = None, scaled: bool = True):
        super().__init__(low, high)
        self.c = _exponents(self.dim, order, coupling)
        self.n = len(self.c)
        norm = np.linalg.norm(self.c, axis=1)
        self.scale = 1.0 / np.sqrt(np.where(norm > 0, norm, 1.0)) if scaled else np.ones(self.n)

    def __call__(self, obs):
        return self.scale * np.cos(np.pi * (self.c @ self.unit(obs)))


def _grid(dim: int, per_dim: int) -> np.ndarray:
    return np.array(list(itertools.product(np.linspace(0, 1, per_dim), repeat=dim)))


class CoarseCoding(_Scaled):
    """Binary features: 1 inside a ball of radius `width` (in unit-cube coordinates) around each centre."""

    def __init__(self, low, high, per_dim: int = 10, width: float = 0.2):
        super().__init__(low, high)
        self.centers, self.width = _grid(self.dim, per_dim), width
        self.n = len(self.centers)

    def __call__(self, obs):
        return (np.linalg.norm(self.centers - self.unit(obs), axis=1) <= self.width).astype(float)


class RBF(_Scaled):
    def __init__(self, low, high, per_dim: int = 5, width: float | None = None, normalized: bool = False):
        super().__init__(low, high)
        self.centers = _grid(self.dim, per_dim)
        self.width = width if width is not None else 1.0 / max(per_dim - 1, 1)
        self.normalized, self.n = normalized, len(self.centers)

    def __call__(self, obs):
        d2 = ((self.centers - self.unit(obs)) ** 2).sum(1)
        x = np.exp(-d2 / (2 * self.width**2))
        return x / x.sum() if self.normalized else x


class TileCoding(_Scaled):
    """`tilings` offset grids with `tiles` cells per dimension.

    Offsets follow the displacement vector (1, 3, 5, ...) advised in S&B §9.5.4, which avoids the diagonal
    artefacts of uniform offsets. `groups` lists the dimensions tiled jointly, e.g. [(0, 1), (2,), (3,)], which
    controls growth: a full grid needs tilings * (tiles+1)^dim features. `hash_size` folds the indices into a
    fixed memory; collisions then act as extra, unintended generalisation.
    Exactly tilings * len(groups) features are active (fewer if hashed indices collide).
    """

    def __init__(self, low, high, tiles: int = 8, tilings: int = 8,
                 groups: Sequence[Sequence[int]] | None = None, hash_size: int | None = None):
        super().__init__(low, high)
        self.tiles, self.tilings = tiles, tilings
        self.groups = [tuple(g) for g in (groups or [range(self.dim)])]
        self._parts, base = [], 0
        for g in self.groups:
            offsets = (np.outer(np.arange(tilings), 2 * np.arange(len(g)) + 1) % tilings) / tilings
            strides = (tiles + 1) ** np.arange(len(g))
            cells = (tiles + 1) ** len(g)
            self._parts.append((np.array(g), offsets, strides, base + cells * np.arange(tilings)))
            base += cells * tilings
        self.hash_size = hash_size if hash_size is not None and hash_size < base else None
        self.n = self.hash_size or base

    def active(self, obs) -> np.ndarray:
        """Indices of the active tiles."""
        u = np.minimum(self.unit(obs), 1.0 - 1e-9) * self.tiles
        idx = np.concatenate([
            base + np.floor(u[g] + off).astype(np.int64) @ strides for g, off, strides, base in self._parts
        ])
        # Fibonacci hashing: deterministic across processes, unlike Python's hash of strings.
        return (idx * 2654435761 % 2**32) * self.hash_size >> 32 if self.hash_size else idx

    def __call__(self, obs):
        x = np.zeros(self.n)
        x[self.active(obs)] = 1.0
        return x


def default_features(env: gym.Env) -> FeatureMap:
    """A reasonable starting point: one-hot, tile coding up to two dimensions, else a sparse Fourier basis."""
    space = env.observation_space
    if isinstance(space, gym.spaces.Discrete):
        return OneHot(int(space.n))
    if isinstance(space, gym.spaces.Box) and len(space.shape) == 1:
        if space.shape[0] <= 2:
            return TileCoding(space.low, space.high)
        return Fourier(space.low, space.high, order=3, coupling=2)
    raise ValueError(f"no default features for {space}; pass features=...")


def feature_matrix(features: FeatureMap, n_states: int, terminal: np.ndarray | None = None) -> np.ndarray:
    """X with rows x(s) for a finite state space; rows of terminal states are zero."""
    X = np.array([features(s) for s in range(n_states)], float)
    if terminal is not None:
        X[terminal] = 0.0
    return X


def require_binary(x: np.ndarray) -> None:
    """Replacing traces are defined for binary features only (S&B §12.5)."""
    if not ((x == 0.0) | (x == 1.0)).all():
        raise ValueError("replacing traces need binary features; use trace='accumulating' or a true online method")
