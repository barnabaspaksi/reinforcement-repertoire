"""Jack's car rental (S&B Example 4.2)."""

import numpy as np
from scipy.stats import poisson

from ..approach_utils.features import Table
from ..core.mdp import MDPEnv, TabularMDP
from .spec import register_task


def _location(request_rate, return_rate, max_cars):
    """Day transition matrix and expected number of rentals, given the cars present in the morning."""
    n = max_cars + 1
    T, rented = np.zeros((n, n)), np.zeros(n)
    for cars in range(n):
        p_rent = poisson.pmf(np.arange(cars + 1), request_rate)
        p_rent[cars] = poisson.sf(cars - 1, request_rate)
        rented[cars] = p_rent @ np.arange(cars + 1)
        for k, p in enumerate(p_rent):
            left = cars - k
            p_return = poisson.pmf(np.arange(n - left), return_rate)
            p_return[-1] = poisson.sf(n - left - 2, return_rate)  # surplus cars leave the problem
            T[cars, left:] += p * p_return
    return T, rented


def _quadratic(env):
    """Second-order polynomial in the two numbers of cars."""
    n = round(env.unwrapped.mdp.n_states ** 0.5)
    i, j = np.divmod(np.arange(n * n), n)
    i, j = i / (n - 1), j / (n - 1)
    return Table(np.column_stack([np.ones(n * n), i, j, i * i, j * j, i * j]))


@register_task("jacks_car_rental", gamma=0.9, book="Example 4.2", continuing=True, features=_quadratic)
def jacks_car_rental(max_cars=20, max_move=5, requests=(3, 4), returns=(3, 2), rent=10.0, move_cost=2.0):
    """Move cars overnight between two locations. State = cars1 * (max_cars+1) + cars2; action a moves
    a - max_move cars from location 1 to 2, clipped to the cars present."""
    n, nA = max_cars + 1, 2 * max_move + 1
    (T1, r1), (T2, r2) = (_location(q, b, max_cars) for q, b in zip(requests, returns))
    P, R = np.zeros((n * n, nA, n * n)), np.zeros((n * n, nA, n * n))
    for i in range(n):
        for j in range(n):
            for a in range(nA):
                move = int(np.clip(a - max_move, -j, i))
                m1, m2 = min(i - move, max_cars), min(j + move, max_cars)
                P[i * n + j, a] = np.outer(T1[m1], T2[m2]).ravel()
                R[i * n + j, a] = rent * (r1[m1] + r2[m2]) - move_cost * abs(move)
    return MDPEnv(TabularMDP(P, R, np.zeros(n * n, bool), 0.9))
