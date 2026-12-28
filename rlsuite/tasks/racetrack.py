"""Racetrack (S&B Exercise 5.12)."""

import gymnasium as gym
import numpy as np

from .spec import register_task

TRACK = ["   ##############F",
         "  ###############F",
         "  ###############F",
         " ################F",
         "#################F",
         "#################F",
         "##########        ",
         "#########         ",
         "#########         ",
         "#########         ",
         " ########         ",
         " ########         ",
         "  #######         ",
         "  #######         ",
         "   ######         ",
         "   ######         ",
         "   SSSSSS         "]


class Racetrack(gym.Env):
    """'#' track, 'S' start line, 'F' finish line. The state is (row, column, upward speed, rightward speed), flattened.

    The 9 actions change each speed by -1, 0 or +1; speeds stay in 0..4 and may not both be zero except on the
    start line. With probability `noise` the change is zero. Leaving the track puts the car back on a random start
    cell with zero speed. Reward -1 per step until the finish line is crossed.
    """

    def __init__(self, track=None, noise=0.1, max_speed=4):
        self.track, self.noise, self.max_speed = track or TRACK, noise, max_speed
        self.shape = (len(self.track), len(self.track[0]), max_speed + 1, max_speed + 1)
        self.starts = [(r, c) for r, row in enumerate(self.track) for c, x in enumerate(row) if x == "S"]
        self.observation_space = gym.spaces.Discrete(int(np.prod(self.shape)))
        self.action_space = gym.spaces.Discrete(9)

    def _obs(self):
        return int(np.ravel_multi_index(self.state, self.shape))

    def _to_start(self):
        self.state = (*self.starts[self.np_random.integers(len(self.starts))], 0, 0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._to_start()
        return self._obs(), {}

    def _cell(self, r, c):
        inside = 0 <= r < self.shape[0] and 0 <= c < self.shape[1]
        return self.track[r][c] if inside else " "

    def step(self, action):
        r, c, up, right = self.state
        if self.np_random.random() >= self.noise:
            d_up, d_right = divmod(int(action), 3)
            new = (int(np.clip(up + d_up - 1, 0, self.max_speed)),
                   int(np.clip(right + d_right - 1, 0, self.max_speed)))
            if new != (0, 0):
                up, right = new
        n = max(up, right)
        for k in range(1, n + 1):  # check every cell on the projected path
            cell = self._cell(r - round(k * up / n), c + round(k * right / n))
            if cell == "F":
                return self._obs(), -1.0, True, False, {}
            if cell == " ":
                self._to_start()
                return self._obs(), -1.0, False, False, {"crash": True}
        self.state = (r - up, c + right, up, right)
        return self._obs(), -1.0, False, False, {}


@register_task("racetrack", gamma=1.0, book="Exercise 5.12", max_steps=2000)
def racetrack(noise=0.1):
    """Drive around a right turn as fast as possible without leaving the track."""
    return Racetrack(noise=noise)
