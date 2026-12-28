"""Gridworlds of the book: Example 3.5, Example 4.1, windy gridworld (Example 6.5), Dyna maze (Example 8.1)."""

import numpy as np

from ..core.mdp import MDPEnv
from .spec import register_task
from .task_utils import mdp_from_rule

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
KINGS_MOVES = MOVES + ((-1, 1), (1, 1), (1, -1), (-1, -1))


@register_task("gridworld_5x5", gamma=0.9, book="Examples 3.5 and 3.8", continuing=True)
def gridworld_5x5():
    """Continuing 5x5 grid with two special states A (+10) and B (+5)."""
    A, A2, B, B2 = 1, 21, 3, 13

    def rule(s, a):
        if s in (A, B):
            return [(1.0, A2 if s == A else B2, 10.0 if s == A else 5.0)]
        r, c = divmod(s, 5)
        r2, c2 = r + MOVES[a][0], c + MOVES[a][1]
        return [(1.0, 5 * r2 + c2, 0.0)] if 0 <= r2 < 5 and 0 <= c2 < 5 else [(1.0, s, -1.0)]

    return MDPEnv(mdp_from_rule(25, 4, rule, gamma=0.9))


@register_task("gridworld_4x4", gamma=1.0, book="Example 4.1", max_steps=1000)
def gridworld_4x4():
    """Shortest path to one of two corners, reward -1 per step."""

    def rule(s, a):
        r, c = divmod(s, 4)
        r2, c2 = r + MOVES[a][0], c + MOVES[a][1]
        return [(1.0, 4 * r2 + c2 if 0 <= r2 < 4 and 0 <= c2 < 4 else s, -1.0)]

    return MDPEnv(mdp_from_rule(16, 4, rule, terminal=(0, 15)))


@register_task("windy_gridworld", gamma=1.0, book="Example 6.5; Exercises 6.9 and 6.10", max_steps=10_000)
def windy_gridworld(kings_moves=False, stochastic=False):
    """7x10 grid with an upward crosswind; the optimal path has 15 steps."""
    rows, cols, wind = 7, 10, (0, 0, 0, 1, 1, 1, 2, 2, 1, 0)
    moves = KINGS_MOVES if kings_moves else MOVES

    def rule(s, a):
        r, c = divmod(s, cols)
        gusts = [-1, 0, 1] if stochastic and wind[c] else [0]
        for g in gusts:
            r2 = np.clip(r + moves[a][0] - wind[c] - g, 0, rows - 1)
            c2 = np.clip(c + moves[a][1], 0, cols - 1)
            yield 1.0 / len(gusts), int(r2 * cols + c2), -1.0

    return MDPEnv(mdp_from_rule(rows * cols, len(moves), rule, terminal=[3 * cols + 7], start=3 * cols))


def maze_mdp(layout: list[str], gamma=0.95, goal_reward=1.0, step_reward=0.0, slip=0.0):
    """Maze from text: '#' wall, 'S' start, 'G' goal. With probability `slip` a random move replaces the chosen."""
    rows, cols = len(layout), len(layout[0])
    cells = "".join(layout)

    def move(s, m):
        r, c = divmod(s, cols)
        r2, c2 = r + m[0], c + m[1]
        s2 = r2 * cols + c2
        return s2 if 0 <= r2 < rows and 0 <= c2 < cols and cells[s2] != "#" else s

    def rule(s, a):
        for b, m in enumerate(MOVES):
            p = (1.0 - slip) * (a == b) + slip / 4
            if p > 0:
                s2 = move(s, m)
                yield p, s2, goal_reward if cells[s2] == "G" else step_reward

    return mdp_from_rule(rows * cols, 4, rule, terminal=[cells.index("G")], gamma=gamma, start=cells.index("S"))


DYNA_MAZE = ["       #G",
             "  #    # ",
             "S #    # ",
             "  #      ",
             "     #   ",
             "         "]


@register_task("dyna_maze", gamma=0.95, book="Example 8.1", max_steps=10_000)
def dyna_maze(slip=0.0):
    """Maze with reward +1 at the goal only; the shortest path has 14 steps."""
    return MDPEnv(maze_mdp(DYNA_MAZE, slip=slip))
