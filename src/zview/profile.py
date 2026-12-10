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
    except (ValueError, argparse.ArgumentTypeError) as error:
        raise ProfileError(f"profile option {key}: {error}") from error

    if action.choices is not None and value not in action.choices:
        choices = ", ".join(map(str, action.choices))
        raise ProfileError(f"profile option {key}: '{value}' is not one of {choices}.")

    return value


def apply(
    args: argparse.Namespace,
    profile: dict,
    commands: dict[str, argparse.ArgumentParser],
    base: Path,
) -> None:
    """
    Set each option of ``profile`` that ``args`` was not given on the command line,
    a relative path joined to ``base``.
    """
    actions = {action.dest: action for action in commands[args.cmd]._actions}
    known = {action.dest for parser in commands.values() for action in parser._actions}
    for key, value in profile.items():
        dest = key.replace("-", "_")
        if dest not in known:
            raise ProfileError(f"profile option '{key}': unknown option for zview")
        elif dest not in actions or dest in getattr(args, "given", ()):
            continue

        value = _convert(actions[dest], key, value)
        if dest in PATH_OPTIONS:
            value = str(base / Path(value).expanduser())

        setattr(args, dest, value)
