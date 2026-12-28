"""Command line interface.

    python -m rlsuite list [--chapter 6] [--kind control] [--tag off-policy]
    python -m rlsuite tasks
    python -m rlsuite info sarsa                      theory: convergence, cost, pitfalls, literature
    python -m rlsuite demo sarsa                      preset experiment
    python -m rlsuite run sarsa windy_gridworld --episodes 300 --set alpha=0.5 epsilon=0.1
"""

from __future__ import annotations

import argparse
import ast

import numpy as np

from .core import KINDS, get, specs
from .experiment import Result, run
from .presets import PRESETS, demo
from .tasks import tasks


def _value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _pairs(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected name=value, got {item!r}")
        out[key] = _value(value)
    return out


def report(result: Result) -> str:
    """Short text summary; it states only what was measured."""
    lines, h = [f"agent       {type(result.agent).__name__}"], result.history
    solution = getattr(result.agent, "solution", None)
    if solution is not None:
        lines.append(f"iterations  {solution.iterations}")
        lines += [f"{k:<11} {v:.6g}" for k, v in solution.info.items() if isinstance(v, float)]
        lines.append(f"V           {np.array2string(solution.V, precision=3, threshold=30, max_line_width=100)}")
    if h.rewards:
        tail = max(len(h.rewards) // 10, 1)
        lines.append(f"reward/step {h.reward_rate():.4g} over {len(h.rewards)} steps, "
                     f"{h.reward_rate(tail):.4g} in the last {tail}")
    elif h.returns:
        n = len(h.returns)
        first, last = np.mean(h.returns[: max(n // 10, 1)]), h.mean_return(max(n // 10, 1))
        lines.append(f"episodes    {n}, {sum(h.lengths)} steps")
        lines.append(f"return      {first:.4g} (first tenth) -> {last:.4g} (last tenth)")
    if result.evaluation is not None:
        e = result.evaluation
        if e.rewards:
            lines.append(f"evaluation  reward/step {e.reward_rate():.4g} over {len(e.rewards)} steps")
            return "\n".join(lines)
        lines.append(f"evaluation  return {e.mean_return():.4g}, length {np.mean(e.lengths):.4g}, "
                     f"{len(e.returns)} episodes")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rlsuite", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="list algorithms")
    p.add_argument("--chapter")
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--tag")
    sub.add_parser("tasks", help="list tasks")
    p = sub.add_parser("info", help="show the theory of an algorithm")
    p.add_argument("algorithm")
    p = sub.add_parser("demo", help="run the preset of an algorithm")
    p.add_argument("algorithm")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("run", help="run an algorithm on a task")
    p.add_argument("algorithm")
    p.add_argument("task", help="registered task or Gymnasium id")
    p.add_argument("--episodes", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--eval", type=int, default=20, metavar="EPISODES")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="hyperparameters")
    p.add_argument("--task-set", nargs="*", default=[], metavar="NAME=VALUE", help="options of the task")
    p.add_argument("--save", metavar="FILE", help="pickle the trained agent")
    args = parser.parse_args(argv)

    if args.command == "list":
        for s in specs(kind=args.kind, tag=args.tag, chapter=args.chapter):
            print(f"{s.book:<9} {s.name:<34} {s.kind:<11} {s.summary}")
    elif args.command == "tasks":
        for t in tasks():
            print(f"{t.name:<24} {t.book:<30} {t.summary}")
    elif args.command == "info":
        s = get(args.algorithm)
        preset = PRESETS.get(s.name)
        print(f"{s.name}  ({s.cls.__module__})\nneeds: {', '.join(sorted(s.needs)) or 'nothing'}"
              f"\ntags:  {', '.join(sorted(s.tags))}\ndemo:  {preset.task if preset else 'none'}\n\n{s.doc.strip()}")
    elif args.command == "demo":
        print(report(demo(args.algorithm, seed=args.seed)))
    else:
        result = run(args.algorithm, args.task, episodes=args.episodes, steps=args.steps, eval_episodes=args.eval,
                     seed=args.seed, task_kwargs=_pairs(args.task_set), **_pairs(args.set))
        print(report(result))
        if args.save:
            result.agent.save(args.save)
