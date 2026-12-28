"""Contracts shared by every algorithm and task. Nothing here is specific to either."""

from .agent import Agent, BatchAgent, Planner, Solution, agent_rng
from .agent_state import AgentStateWrapper, HistoryWindow, StateUpdate
from .mdp import MDPEnv, TabularMDP, mdp_from_env
from .registry import KINDS, AlgorithmSpec, get, names, register, specs
from .runner import History, Transition, collect, evaluate, train

__all__ = [
    "Agent", "agent_rng", "BatchAgent", "Planner", "Solution", "AgentStateWrapper", "HistoryWindow", "StateUpdate",
    "KINDS", "MDPEnv", "TabularMDP", "mdp_from_env", "AlgorithmSpec", "get", "names", "register", "specs",
    "History", "Transition", "collect", "evaluate", "train",
]
