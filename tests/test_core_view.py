# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from zview.frontend.tui.views.core import RegisterCell, _path_tree

BASE = "/ws/app/build/zephyr"
FULL = [(0, "/ws/", False), (1, "zephyr/", False), (2, "kernel/", False), (3, "fatal.c", True)]


@pytest.mark.parametrize(
    ("rows", "tree"),
    [
        (5, FULL),
        (4, FULL),
        (3, [(0, "/ws/", False), (1, "…/", False), (2, "fatal.c", True)]),
        (2, [(0, "…/", False), (1, "fatal.c", True)]),
        (1, [(0, "fatal.c", True)]),
        (0, []),
    ],
    ids=["room to spare", "exact fit", "folded", "root folded", "file only", "no room"],
)
def test_a_path_tree_folds_the_directories_under_its_root(rows, tree):
    assert _path_tree("/ws/zephyr/kernel/fatal.c", BASE, rows) == tree


def test_a_path_outside_the_base_hangs_from_the_filesystem_root():
    tree = _path_tree("/opt/sdk/stdio.h", BASE, 4)

    assert tree == [(0, "/", False), (1, "opt/", False), (2, "sdk/", False), (3, "stdio.h", True)]


def test_a_relative_path_has_no_root_row():
    assert _path_tree("kernel/fatal.c", BASE, 4) == [(0, "kernel/", False), (1, "fatal.c", True)]


@pytest.mark.parametrize(
    ("room", "shown"),
    [(20, "(in main's stack)"), (10, "(in main…)"), (3, "")],
)
def test_a_register_note_is_cut_to_its_room(room, shown):
    assert RegisterCell("r0", "0x20002010", "in main's stack").shown_note(room) == shown
