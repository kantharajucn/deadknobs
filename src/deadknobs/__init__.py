"""Find the hyperparameters in your config that silently do nothing."""

from __future__ import annotations

import atexit
import copy
import dataclasses
import difflib
import enum
import sys
from collections.abc import ItemsView, Iterator, ValuesView
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rich.console import RenderableType

__all__ = ["DeadKnobError", "Fallback", "Report", "Tracked", "check", "report", "track", "untrack"]

_Path = tuple[object, ...]
_MISSING = object()


class DeadKnobError(ValueError):
    """The config sets knobs that no code has read."""


class _Usage(enum.IntEnum):
    UNREAD = 0
    BULK = 1  # only seen via .items()/.values(), which is also what loggers do
    READ = 2


class _Index(int):
    """A list position, so paths render as `layers[0]` rather than `layers.0`."""


@dataclasses.dataclass(frozen=True)
class _Miss:
    default: str
    site: str


class _Ledger:
    """What happened to every knob; shared by all nested dicts and copies of one config."""

    def __init__(self) -> None:
        self.usage: dict[_Path, _Usage] = {}
        self.misses: dict[_Path, _Miss] = {}

    def mark_mut(self, path: _Path, usage: _Usage) -> None:
        # Keys added after track() are the program's own, not knobs someone set.
        if self.usage.get(path, _Usage.READ) < usage:
            self.usage[path] = usage

    def miss_mut(self, path: _Path, default: str) -> None:
        if path not in self.misses:
            self.misses[path] = _Miss(default=default, site=_call_site())


@dataclasses.dataclass(frozen=True)
class Fallback:
    """Code asked for a key the config does not have, and carried on without it."""

    key: str
    default: str
    site: str
    did_you_mean: str | None

    def __str__(self) -> str:
        hint = "" if self.did_you_mean is None else f"  <- did you mean {self.did_you_mean!r}?"
        return f"{self.key} -> {self.default}  ({self.site}){hint}"


@dataclasses.dataclass(frozen=True)
class Report:
    dead: tuple[str, ...]
    bulk_only: tuple[str, ...]
    fallbacks: tuple[Fallback, ...]

    def __str__(self) -> str:
        sections = [
            ("DEAD: set in config, never read", self.dead),
            ("BULK ONLY: seen by .items()/.values(), maybe just logging", self.bulk_only),
            ("FALLBACK: not in config, code used a default", self.fallbacks),
        ]
        lines = [
            line
            for title, entries in sections
            if len(entries) > 0
            for line in (f"{title} ({len(entries)})", *(f"  {entry}" for entry in entries))
        ]
        return "\n".join(
            ["deadknobs report", *lines] if len(lines) > 0 else ["deadknobs: all clear"]
        )

    def __rich__(self) -> RenderableType:
        """How Rich draws the report. Only Rich calls this, so only then must it be installed."""
        from rich.table import Table
        from rich.text import Text

        rows = [
            *(("DEAD", "red", key, "set in config, never read") for key in self.dead),
            *(("BULK ONLY", "cyan", key, "maybe just logging") for key in self.bulk_only),
            *(("FALLBACK", "yellow", miss.key, _explain(miss)) for miss in self.fallbacks),
        ]
        if len(rows) == 0:
            return Text("deadknobs: all clear", style="green")
        table = Table(title="deadknobs report", title_justify="left")
        table.add_column("Finding", no_wrap=True)
        table.add_column("Knob", overflow="fold")
        table.add_column("What happened", overflow="fold")
        for finding, color, key, explanation in rows:
            # Text, not str: Rich would read a key like "[red]" as markup.
            table.add_row(Text(finding, style=f"bold {color}"), Text(key), Text(explanation))
        return table


class Tracked(dict[Any, Any]):
    """A dict (with attribute access) that records which keys are read."""

    __slots__ = ("_ledger", "_path")
    _ledger: _Ledger
    _path: _Path

    def __init__(self, contents: dict[Any, Any], ledger: _Ledger, path: _Path) -> None:
        super().__init__(contents)
        object.__setattr__(self, "_ledger", ledger)
        object.__setattr__(self, "_path", path)

    def _found(self, key: object, default: str) -> bool:
        path = (*self._path, key)
        if dict.__contains__(self, key):
            self._ledger.mark_mut(path, _Usage.READ)
            return True
        self._ledger.miss_mut(path, default)
        return False

    def _mark_bulk(self) -> None:
        for key in dict.keys(self):
            self._ledger.mark_mut((*self._path, key), _Usage.BULK)

    def __getitem__(self, key: Any) -> Any:
        found = super().__getitem__(key)  # a missing key raises here: loud, so not our concern
        self._ledger.mark_mut((*self._path, key), _Usage.READ)
        return found

    def __contains__(self, key: object) -> bool:
        return self._found(key, "absent")

    def get(self, key: Any, default: Any = None) -> Any:
        return super().__getitem__(key) if self._found(key, _short_repr(default)) else default

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._found(key, _short_repr(default))
        return super().setdefault(key, default)

    def pop(self, key: Any, default: Any = _MISSING) -> Any:
        if default is _MISSING:
            self._ledger.mark_mut((*self._path, key), _Usage.READ)
            return super().pop(key)
        self._found(key, _short_repr(default))
        return super().pop(key, default)

    def __iter__(self) -> Iterator[Any]:
        # Overriding this (even trivially) stops CPython's fast path from copying the raw
        # table, so `f(**cfg)` and `{**cfg}` go through __getitem__ and count as reads.
        return super().__iter__()

    def items(self) -> ItemsView[Any, Any]:  # type: ignore[override]
        self._mark_bulk()
        return super().items()

    def values(self) -> ValuesView[Any]:  # type: ignore[override]
        self._mark_bulk()
        return super().values()

    def __getattr__(self, name: str) -> Any:
        # Underscore names are protocol probes (copy, IPython, numpy), not config keys.
        if not name.startswith("_") and self._found(name, "AttributeError"):
            return super().__getitem__(name)
        raise AttributeError(name)

    def __setattr__(self, name: str, new_value: Any) -> None:
        self[name] = new_value

    def __delattr__(self, name: str) -> None:
        if not dict.__contains__(self, name):
            raise AttributeError(name)
        del self[name]

    # Copies and merges keep the same ledger: reading a copy is still reading the knob.

    def _with(self, contents: dict[Any, Any]) -> Tracked:
        return Tracked(contents, self._ledger, self._path)

    def _raw(self) -> dict[Any, Any]:
        return dict(dict.items(self))

    def copy(self) -> Tracked:
        return self._with(self._raw())

    __copy__ = copy

    def __deepcopy__(self, memo: dict[int, Any]) -> Tracked:
        duplicate = self._with({})
        memo[id(self)] = duplicate
        for key, value in dict.items(self):
            duplicate[key] = copy.deepcopy(value, memo)
        return duplicate

    def __or__(self, other: Any) -> Any:
        return self._with(self._raw() | other) if isinstance(other, dict) else NotImplemented

    def __ror__(self, other: Any) -> Any:
        return self._with(other | self._raw()) if isinstance(other, dict) else NotImplemented

    def __reduce__(self) -> tuple[Any, ...]:
        return track, (untrack(self),)


def track(config: dict[Any, Any], *, at_exit: bool = False) -> Tracked:
    """Return a tracked copy of `config`. Use it wherever you used the original.

    With `at_exit=True`, print the report to stderr when the process ends normally.
    """
    if not isinstance(config, dict):
        raise TypeError(
            f"track() needs a dict, got {type(config).__name__}. Convert first, e.g. "
            "vars(args), dataclasses.asdict(cfg) or OmegaConf.to_container(cfg, resolve=True)"
        )
    tracked: Tracked = _wrap(untrack(config), _Ledger(), ())
    if at_exit:
        atexit.register(_print_report, tracked)
    return tracked


def untrack(config: Any) -> Any:
    """Return plain dicts and lists, without counting as a read. Use for logging and saving."""
    if isinstance(config, dict):
        return {key: untrack(value) for key, value in dict.items(config)}
    if type(config) is list:
        return [untrack(value) for value in config]
    return config


def report(config: Tracked) -> Report:
    """Summarise what has been read so far, for the whole config `config` belongs to."""
    ledger = config._ledger
    unread = [path for path, usage in ledger.usage.items() if usage is _Usage.UNREAD]
    unread_set = set(unread)
    parents = {path[:-1] for path in ledger.usage}
    return Report(
        # An untouched section is one finding, not one per key inside it.
        dead=tuple(
            _render(path)
            for path in unread
            if not any(path[:end] in unread_set for end in range(1, len(path)))
        ),
        bulk_only=tuple(
            _render(path)
            for path, usage in ledger.usage.items()
            if usage is _Usage.BULK and path not in parents
        ),
        fallbacks=tuple(
            Fallback(
                key=_render(path),
                default=miss.default,
                site=miss.site,
                did_you_mean=_closest(path, unread),
            )
            for path, miss in ledger.misses.items()
        ),
    )


def check(config: Tracked, *, allow: tuple[str, ...] = ()) -> None:
    """Raise DeadKnobError if any knob is dead. `allow` exempts keys and whole sections."""
    summary = report(config)
    dead = [
        key
        for key in summary.dead
        if not any(key == ok or key.startswith((f"{ok}.", f"{ok}[")) for ok in allow)
    ]
    if len(dead) > 0:
        raise DeadKnobError(f"{len(dead)} dead knob(s): {', '.join(dead)}\n{summary}")


def _wrap(value: Any, ledger: _Ledger, path: _Path) -> Any:
    if isinstance(value, dict):
        wrapped = {}
        for key, child in value.items():
            child_path = (*path, key)
            ledger.usage[child_path] = _Usage.UNREAD
            wrapped[key] = _wrap(child, ledger, child_path)
        return Tracked(wrapped, ledger, path)
    if type(value) is list:
        return [_wrap(child, ledger, (*path, _Index(i))) for i, child in enumerate(value)]
    return value


def _closest(path: _Path, unread: list[_Path]) -> str | None:
    """The unread knob most likely meant by `path`: a similar name, or same name elsewhere."""
    by_name: dict[str, _Path] = {}
    for candidate in unread:
        name = str(candidate[-1])
        if name not in by_name or candidate[:-1] == path[:-1]:
            by_name[name] = candidate
    matches = difflib.get_close_matches(str(path[-1]), by_name, n=1, cutoff=0.75)
    return _render(by_name[matches[0]]) if len(matches) > 0 else None


def _render(path: _Path) -> str:
    return "".join(
        f"[{int(part)}]" if isinstance(part, _Index) else f".{part}" for part in path
    ).removeprefix(".")


def _short_repr(value: object) -> str:
    # Avoid repr() on arbitrary objects: a default may be a huge tensor.
    if value is None or isinstance(value, (bool, int, float, str)):
        text = repr(value)
        return text if len(text) <= 60 else f"{text[:57]}..."
    return f"<{type(value).__name__}>"


def _explain(miss: Fallback) -> str:
    hint = "" if miss.did_you_mean is None else f", did you mean {miss.did_you_mean}?"
    return f"used {miss.default}{hint} ({miss.site})"


def _call_site() -> str:
    frame = sys._getframe(1)
    while frame.f_code.co_filename == __file__ and frame.f_back is not None:
        frame = frame.f_back
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def _print_report(config: Tracked) -> None:
    # After a crash most knobs are unread simply because the run never got there.
    if hasattr(sys, "last_value"):
        return
    summary = report(config)
    try:
        from rich.console import Console
    except ImportError:
        print(summary, file=sys.stderr)
        return
    console = Console(stderr=True)
    if console.is_terminal:
        console.print(summary)
    else:  # logs and pipes get the plain text, which is easy to grep
        print(summary, file=sys.stderr)
