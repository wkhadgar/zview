# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Named sets of zview options, read from a zview.toml."""

import argparse
import os
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

FILE_NAME = "zview.toml"

# The options that take a path, read relative to the file's own directory.
PATH_OPTIONS = frozenset({"elf_file", "build_dir", "output", "input"})

# The two sources dump reads from, a board or a recording, keyed by their picking option.
SOURCES = {
    "runner": frozenset({"runner", "runner_target", "frequency", "jlink_ip"}),
    "input": frozenset({"input"}),
}


def typed_sources(args: argparse.Namespace) -> set[str]:
    """The sources the command line picked, with a value or left empty."""
    return {side for side, dests in SOURCES.items() if dests & args.given}


# The value of an -i or -r left empty: that option as the profile gives it.
FROM_PROFILE = object()


class ProfileError(ValueError):
    """A profile file that cannot be read, or a profile or option it lacks."""


def find_file(start: Path) -> Path | None:
    """The nearest zview.toml from ``start`` up, else the user's, else ``None``."""
    for directory in (start, *start.parents):
        if (directory / FILE_NAME).is_file():
            return directory / FILE_NAME

    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    user = config / "zview" / FILE_NAME
    return user if user.is_file() else None


def load(path: Path, name: str | None) -> dict:
    """Profile ``name`` of ``path``, else its default one, else no options."""
    try:
        table = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ProfileError(f"{path}: {error}") from error

    profiles = table.get("profile", {})
    name = name or table.get("default")
    if name is None:
        return {}

    if name not in profiles:
        names = ", ".join(profiles) or "none"
        raise ProfileError(f"{path} has no profile '{name}'. Available profiles: [{names}].")

    return profiles[name]


def _convert(action: argparse.Action, key: str, value):
    """``value`` as the command line would give it to ``action``."""
    try:
        if isinstance(value, str) and action.type is not None:
            value = action.type(value)
    except argparse.ArgumentTypeError as error:
        raise ProfileError(f"profile option '{key}': {error}") from error
    except ValueError as error:
        raise ProfileError(f"profile option '{key}': '{value}' is not a valid value.") from error

    if action.choices is not None and value not in action.choices:
        choices = ", ".join(map(str, action.choices))
        raise ProfileError(f"profile option '{key}': '{value}' is not one of {choices}.")

    return value


def apply(
    args: argparse.Namespace,
    profile: dict,
    commands: dict[str, argparse.ArgumentParser],
    base: Path,
) -> dict[str, object]:
    """
    Set each option of ``profile`` that was not typed on the command line. An -i
    or -r left empty counts as untyped. A relative path is joined to ``base``.
    Returns the options left unused because the other source was picked.
    Raises ``ProfileError`` for an unknown option, a bad value, or both
    sources with none picked.
    """
    actions = {action.dest: action for action in commands[args.cmd]._actions}
    known = {action.dest for parser in commands.values() for action in parser._actions}
    typed = {dest for dest in args.given if getattr(args, dest) is not FROM_PROFILE}

    sides = SOURCES if all(side in actions for side in SOURCES) else {}
    picked = typed_sources(args) & sides.keys()
    held = {
        side: {key: value for key, value in profile.items() if key.replace("-", "_") in dests}
        for side, dests in sides.items()
    }
    held = {side: options for side, options in held.items() if options}
    unused = {key: value for side in _unused(picked, held) for key, value in held[side].items()}

    for key, value in profile.items():
        dest = key.replace("-", "_")
        if dest not in known:
            raise ProfileError(f"profile option '{key}': unknown option for zview")
        elif (key in unused) or (dest not in actions) or (dest in typed):
            continue

        value = _convert(actions[dest], key, value)
        if dest in PATH_OPTIONS:
            value = str(base / Path(value).expanduser())

        setattr(args, dest, value)

    return unused


def as_options(options: dict) -> str:
    """``options`` written as they would be typed: ``--key value``."""
    return " ".join(f"--{key} {value}" for key, value in options.items())


def _unused(picked: set[str], held: dict[str, dict]) -> set[str]:
    """
    The sources whose profile options go unused, from the sources the command line
    ``picked`` and the options the profile ``held`` for each. Raises ``ProfileError``
    when the profile holds both and nothing picks one.
    """
    if not picked and held.keys() == SOURCES.keys():
        probe, recording = map(as_options, held.values())
        raise ProfileError(
            f"the profile gives a probe, {probe}, and a recording, {recording}: "
            "type -i or -r to pick one"
        )

    return held.keys() - picked if picked else set()
