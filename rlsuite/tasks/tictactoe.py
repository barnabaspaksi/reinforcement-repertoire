"""Tic-tac-toe against a fixed opponent (S&B §1.5), with afterstates (§6.8)."""

import gymnasium as gym
import numpy as np

from .spec import register_task

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
POWERS = 3 ** np.arange(9)


def decode(obs: int) -> np.ndarray:
    """Board of 9 cells: 0 empty, 1 the agent, 2 the opponent."""
    return int(obs) // POWERS % 3


def wins(board, player) -> bool:
    return any(all(board[i] == player for i in line) for line in LINES)


class RandomOpponent:
    def __call__(self, board, rng):
        return int(rng.choice(np.flatnonzero(board == 0)))


class TicTacToe(gym.Env):
    """The agent moves first. Reward +1 for a win, -1 for a loss, 0 otherwise. Playing on an occupied cell raises.

    `opponent(board, rng)` returns the cell of its move; it sees itself as player 2.
    """

    def __init__(self, opponent=None):
        self.opponent = opponent or RandomOpponent()
        self.observation_space, self.action_space = gym.spaces.Discrete(3**9), gym.spaces.Discrete(9)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.board = np.zeros(9, int)
        return 0, {}

    @staticmethod
    def afterstates(obs) -> dict[int, int]:
        """Board index right after each legal move, before the opponent answers."""
        return {int(a): int(obs + POWERS[a]) for a in np.flatnonzero(decode(obs) == 0)}

    def step(self, action):
        if self.board[action] != 0:
            raise ValueError(f"cell {action} is occupied")
        self.board[action] = 1
        if wins(self.board, 1):
            return self._result(1.0, True)
        if not (self.board == 0).any():
            return self._result(0.0, True)
        self.board[self.opponent(self.board, self.np_random)] = 2
        return self._result(-1.0, True) if wins(self.board, 2) else self._result(0.0, False)

    def _result(self, reward, done):
        return int(self.board @ POWERS), reward, done, False, {}


@register_task("tictactoe", gamma=1.0, book="§1.5")
def tictactoe(opponent=None):
    """Tic-tac-toe as first player against a random opponent, or any given one."""
    return TicTacToe(opponent)
