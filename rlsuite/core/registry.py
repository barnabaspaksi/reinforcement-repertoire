"""Algorithm registry: one entry per approach, carrying the metadata used to search and build it."""

from __future__ import annotations

import importlib
import pkgutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

KINDS = ("bandit", "control", "prediction", "solver", "batch")


@dataclass(frozen=True)
class AlgorithmSpec:
    """name:   registry key
    book:      section of S&B 2nd ed., or the chapter it extends (e.g. "ext 11")
    kind:      "bandit" | "control" | "prediction" | "solver" | "batch"
    needs:     subset of {"discrete", "model", "features", "policy", "torch"}: what the task must supply
    tags:      free keywords for searching, e.g. "off-policy", "average-reward"
    """

    name: str
    book: str
    kind: str
    needs: frozenset[str]
    tags: frozenset[str]
    cls: type = field(repr=False)

    @property
    def doc(self) -> str:
        return sys.modules[self.cls.__module__].__doc__ or ""

    @property
    def summary(self) -> str:
        return self.doc.strip().splitlines()[0] if self.doc else ""


_REGISTRY: dict[str, AlgorithmSpec] = {}
_loaded = False


def register(name: str, *, book: str, kind: str, needs: tuple[str, ...] = (),
             tags: tuple[str, ...] = ()) -> Callable[[type], type]:
    """Class decorator that adds an algorithm to the registry."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    def wrap(cls: type) -> type:
        old = _REGISTRY.get(name)
        if old is not None and old.cls.__qualname__ != cls.__qualname__:
            raise ValueError(f"algorithm {name!r} is already registered by {old.cls}")
        cls.spec = _REGISTRY[name] = AlgorithmSpec(name, book, kind, frozenset(needs), frozenset(tags), cls)
        return cls

    return wrap


def _load_all() -> None:
    """Import every module below `rlsuite.algorithms` once, so that they register themselves."""
    global _loaded
    if _loaded:
        return
    import rlsuite.algorithms as root

    for module in pkgutil.walk_packages(root.__path__, root.__name__ + "."):
        try:
            importlib.import_module(module.name)
        except ModuleNotFoundError as error:
            if error.name != "torch":  # deep algorithms are optional
                raise
    _loaded = True


def get(name: str) -> AlgorithmSpec:
    _load_all()
    if name not in _REGISTRY:
        import difflib

        close = difflib.get_close_matches(name, _REGISTRY, n=3)
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise KeyError(f"unknown algorithm {name!r}.{hint} Deep algorithms need the 'deep' extra (torch).")
    return _REGISTRY[name]


def specs(*, kind: str | None = None, tag: str | None = None, chapter: str | None = None) -> list[AlgorithmSpec]:
    """Registered algorithms, optionally filtered. `chapter="6"` matches both "6.4" and "ext 6"."""
    _load_all()
    found = [
        s for s in _REGISTRY.values()
        if (kind is None or s.kind == kind) and (tag is None or tag in s.tags or tag in s.needs)
        and (chapter is None or s.book.removeprefix("ext ").split(".")[0] == str(chapter))
    ]
    return sorted(found, key=_book_order)


def _book_order(s: AlgorithmSpec):
    parts = s.book.removeprefix("ext ").split(".")
    return (int(parts[0]), s.book.startswith("ext"), [int(p) for p in parts[1:]], s.name)


def names(**filters) -> list[str]:
    return [s.name for s in specs(**filters)]
