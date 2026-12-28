"""Mazes that change during the run: blocking maze (S&B Example 8.2) and shortcut maze (Example 8.3)."""

from ..core.mdp import MDPEnv
from .gridworlds import maze_mdp
from .spec import register_task


class ChangingMDPEnv(MDPEnv):
    """Switches to the next model once the total number of steps over all episodes reaches each change time."""

    def __init__(self, models, change_times):
        super().__init__(models[0])
        self.models, self.change_times, self.total_steps = models, change_times, 0

    def step(self, action):
        self.total_steps += 1
        self.mdp = self.models[sum(self.total_steps > t for t in self.change_times)]
        return super().step(action)


def _maze(barrier: str):
    return maze_mdp(["        G", " " * 9, " " * 9, barrier, " " * 9, "   S     "])


@register_task("blocking_maze", gamma=0.95, book="Example 8.2", max_steps=10_000)
def blocking_maze(change=1000):
    """The short path closes and a longer one opens after `change` steps."""
    return ChangingMDPEnv([_maze("######## "), _maze(" ########")], [change])


@register_task("shortcut_maze", gamma=0.95, book="Example 8.3", max_steps=10_000)
def shortcut_maze(change=3000):
    """A shorter path opens after `change` steps while the old one stays open."""
    return ChangingMDPEnv([_maze(" ########"), _maze(" ####### ")], [change])
