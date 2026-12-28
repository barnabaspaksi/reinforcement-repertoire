"""Four-room gridworld with hallway options (Sutton, Precup & Singh, 1999; S&B §17.2)."""

from collections import deque

from ..approach_utils.options import Option, primitive_options
from ..core.mdp import MDPEnv
from .gridworlds import MOVES, maze_mdp
from .spec import register_task

LAYOUT = ["#############",
          "#S    #     #",
          "#     #     #",
          "#           #",
          "#     #     #",
          "#     #     #",
          "## ####     #",
          "#     ### ###",
          "#     #     #",
          "#     #     #",
          "#           #",
          "#     #    G#",
          "#############"]
COLS = len(LAYOUT[0])
HALLWAYS = {3 * COLS + 6, 6 * COLS + 2, 7 * COLS + 9, 10 * COLS + 6}


def _free(s):
    return LAYOUT[s // COLS][s % COLS] != "#"


def _neighbours(s):
    return [(a, s + dr * COLS + dc) for a, (dr, dc) in enumerate(MOVES)]


def _room(seed):
    room, queue = {seed}, deque([seed])
    while queue:
        for _, n in _neighbours(queue.popleft()):
            if _free(n) and n not in HALLWAYS and n not in room:
                room.add(n)
                queue.append(n)
    return frozenset(room)


class _GoTo:
    """Shortest path to a hallway within one room; also the termination and initiation functions of the option."""

    def __init__(self, room, target, other):
        self.target, self.actions = target, {}
        queue, allowed = deque([target]), room | {other}
        while queue:
            s = queue.popleft()
            for a, n in _neighbours(s):
                if n in allowed and n not in self.actions:
                    self.actions[n] = (a + 2) % 4  # the opposite move leads from n back to s
                    queue.append(n)

    def policy(self, s):
        return self.actions[s]

    def termination(self, s):
        return 0.0 if s in self.actions else 1.0

    def initiation(self, s):
        return s in self.actions


def hallway_options(include_primitive=True) -> list[Option]:
    """Two options per room, each leading to one of its hallways; by default together with the primitive actions."""
    free = [s for s in range(len(LAYOUT) * COLS) if _free(s) and s not in HALLWAYS]
    options = primitive_options(4) if include_primitive else []
    for i, room in enumerate(sorted({_room(s) for s in free}, key=min)):
        doors = sorted(h for h in HALLWAYS if any(n in room for _, n in _neighbours(h)))
        for target, other in (doors, doors[::-1]):
            go = _GoTo(room, target, other)
            options.append(Option(go.policy, go.termination, go.initiation, f"room {i} to {divmod(target, COLS)}"))
    return options


@register_task("four_rooms", gamma=0.95, book="§17.2", max_steps=2000, hints={"options": hallway_options()})
def four_rooms(slip=0.0):
    """Four rooms joined by hallways, reward +1 at the goal in the opposite corner."""
    return MDPEnv(maze_mdp(LAYOUT, slip=slip))
