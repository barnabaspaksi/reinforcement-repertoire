"""rlsuite: reinforcement learning algorithms mapped to Sutton & Barto (2nd ed.), Bertsekas and successors.

    run(algorithm, task, ...)     learn, solve or fit, and return the agent and its history
    build(algorithm, task, ...)   only create the agent and the environment
    demo(algorithm)               run the preset experiment of an algorithm
    specs(), tasks()              list what is available
"""

from .core import get, names, register, specs
from .experiment import Result, build, run
from .presets import PRESETS, demo
from .tasks import get_task, register_task, tasks

__version__ = "0.1.0"
__all__ = ["run", "build", "demo", "specs", "names", "get", "register", "tasks", "get_task", "register_task",
           "Result", "PRESETS"]
