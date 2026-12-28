"""Domain tasks. They never import an algorithm; algorithms never import them. `experiment.py` joins the two."""

from . import (  # noqa: F401  (importing registers the tasks)
    access_control,
    baird,
    bandits,
    changing_mazes,
    four_rooms,
    gambler,
    gridworlds,
    gymnasium_tasks,
    jacks_car_rental,
    racetrack,
    random_walks,
    recycling_robot,
    river_swim,
    short_corridor,
    small_examples,
    spiders_and_flies,
    tictactoe,
)
from .spec import TaskSpec, as_task, get_task, register_task, tasks

__all__ = ["TaskSpec", "as_task", "get_task", "register_task", "tasks"]
