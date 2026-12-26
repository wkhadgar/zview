# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""What each group's infos mean to whoever shows them, declared once per group."""

import dataclasses
import enum
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, get_args, get_type_hints


class Level(enum.Enum):
    """How much an info's state asks for attention."""

    QUIET = enum.auto()
    # In use, or with threads queued on it.
    BUSY = enum.auto()
    # Turning callers away: contended, full, exhausted or refusing.
    BLOCKED = enum.auto()


@dataclass(frozen=True)
class State:
    """An info at a glance: how full it is, a caption, and its level."""

    fill: float
    text: str
    level: Level


def level(*, is_blocked: bool = False, is_busy: bool = False) -> Level:
    """The first level that applies."""
    return next(
        lvl
        for applies, lvl in (
            (is_blocked, Level.BLOCKED),
            (is_busy, Level.BUSY),
            (True, Level.QUIET),
        )
        if applies
    )


class Unit(enum.Enum):
    """What a field's number counts."""

    BYTES = "bytes"
    PERCENT = "percent"
    TICKS = "ticks"
    COUNT = "count"
    ADDRESS = "address"
    SECONDS = "seconds"


@dataclass(frozen=True)
class FieldDoc:
    """
    A field's meaning, its unit where it is a number, and its type in JSON where
    ``to_json`` writes it in another shape than the row holds it.
    """

    meaning: str
    unit: Unit | None = None
    json_type: str | None = None


# The fields every kind's JSON adds to its info's own.
SUMMARY_FIELDS: dict[str, FieldDoc] = {
    "line": FieldDoc("The row as one line of zview dump."),
    "glance.fill": FieldDoc("How full the row's bar is.", Unit.PERCENT),
    "glance.text": FieldDoc("The caption on the row's bar."),
    "glance.level": FieldDoc(
        "quiet, busy (in use or with threads waiting) or blocked (turning callers away)."
    ),
}


def location_fields(prefix: str, what: str, sited: str) -> dict[str, FieldDoc]:
    """A ``Location``'s fields dotted under ``prefix``, for ``what`` it points at."""
    return {
        f"{prefix}.address": FieldDoc(f"Where {what} is in target memory.", Unit.ADDRESS),
        f"{prefix}.symbol": FieldDoc(f"The symbol at {what}, if the ELF has one."),
        f"{prefix}.site": FieldDoc(
            f"The source path and line {what} is {sited} at, if the ELF knows."
        ),
        f"{prefix}.offset": FieldDoc(
            f"How far into its symbol the address of {what} is, 0 at its start.", Unit.BYTES
        ),
    }


def object_fields(struct: str) -> dict[str, FieldDoc]:
    """The fields every kernel object's row carries, for a ``struct`` such as ``k_sem``."""
    return {
        "name": FieldDoc(f"The {struct}'s symbol, with its index or address when it has several."),
        **location_fields("location", f"the {struct}", "declared"),
        "waiters": FieldDoc(
            "The threads queued on it, in queue order. Null where the build's wait queue "
            "layout cannot be walked."
        ),
    }


def field_paths(info_type: type, prefix: str = "") -> Iterator[tuple[str, object]]:
    """Each field of ``info_type`` and its type, a nested info's fields dotted under it."""
    hints = get_type_hints(info_type)
    for field in dataclasses.fields(info_type):
        hint = hints[field.name]
        nested = [arg for arg in (*get_args(hint), hint) if dataclasses.is_dataclass(arg)]
        if nested:
            yield from field_paths(nested[0], f"{prefix}{field.name}.")
        else:
            yield f"{prefix}{field.name}", hint


def type_name(hint: object) -> str:
    """A field's type as Python writes it, such as ``int | None``."""
    if get_args(hint):
        return str(hint).replace("typing.", "")
    return hint.__name__


def waiters_text(waiters: tuple[str, ...] | None) -> str:
    """A wait queue in a dump line: ``unknown`` when it was not walked, ``-`` when empty."""
    if waiters is None:
        return "unknown"

    return ",".join(waiters) if waiters else "-"


class Kind(ABC):
    """
    One group's infos as a reader sees them, keyed like its kernel ``Group``.

    ``label`` and ``title`` name the kind in a table and on its aggregate row,
    ``pressure`` is the word for an info that is ``BLOCKED``, ``state`` reads
    one info at a glance, and ``listed`` says whether a table lists it. A view
    lists the kinds its selection reads. A kind that no table lists leaves
    ``label`` and ``title`` unset.
    """

    key: ClassVar[str]
    label: ClassVar[str | None] = None
    title: ClassVar[str | None] = None
    pressure: ClassVar[str] = "contended"
    # The row type, and each of its fields' meaning, dotted for a nested info's.
    info: ClassVar[type]
    fields: ClassVar[dict[str, FieldDoc]]

    @classmethod
    def catalog(cls) -> list[dict]:
        """Every field a row of this kind carries, with its type, unit and meaning."""
        typed = [(path, type_name(hint)) for path, hint in field_paths(cls.info)]
        summary = [(path, "str" if path != "glance.fill" else "float") for path in SUMMARY_FIELDS]
        docs = {**cls.fields, **SUMMARY_FIELDS}
        return [
            {
                "name": path,
                "type": docs[path].json_type or kind,
                "unit": None if docs[path].unit is None else docs[path].unit.value,
                "meaning": docs[path].meaning,
            }
            for path, kind in (*typed, *summary)
        ]

    @abstractmethod
    def dump(self, info) -> str:
        """The info as one line of ``zview dump``."""

    def state(self, info) -> State | None:
        """The info at a glance, or ``None`` for a kind or an info without one."""
        return None

    def listed(self, info) -> bool:
        return True

    def to_json(self, info) -> dict:
        """
        Return the info's fields, its dump line as ``line``, and its state as
        ``glance`` where it has one. The key is not ``state`` because a thread
        already has a ``state`` field.
        """
        row = dataclasses.asdict(info)
        row["line"] = self.dump(info)
        if (state := self.state(info)) is not None:
            row["glance"] = {
                "fill": state.fill,
                "text": state.text,
                "level": state.level.name.lower(),
            }
        return row

    def in_use(self, info) -> bool:
        """Held or working, with or without threads queued on it."""
        return False
