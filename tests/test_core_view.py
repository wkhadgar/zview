# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

import bisect

import pytest

from zview.frontend.tui.views.core import (
    RegisterCell,
    _column_widths,
    _path_tree,
    _registers_footer,
    _scroll_starts,
)


@pytest.mark.parametrize(
    ("first", "last", "is_carried_shown", "footer"),
    [
        (1, 17, False, ""),
        (1, 17, True, "'~' carried, may be stale"),
        (1, 9, False, "Registers: 1-9 of 17"),
        (5, 13, True, "Registers: 5-13 of 17 | '~' carried, may be stale"),
    ],
)
def test_the_footer_counts_the_registers_shown(first, last, is_carried_shown, footer):
    assert _registers_footer(first, last, 17, is_carried_shown) == footer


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


@pytest.mark.parametrize(("columns", "row"), [(2, 2), (4, 1)])
def test_a_resize_keeps_the_register_the_box_scrolled_to(columns, row):
    cells = [RegisterCell(f"r{n}", "0x00000000") for n in range(12)]
    registers = [cells[i : i + columns] for i in range(0, len(cells), columns)]

    starts = _scroll_starts(registers, 2)

    assert bisect.bisect_right(starts, 5) - 1 == row


def test_the_scroll_stops_where_the_last_rows_fill_the_box():
    registers = [[RegisterCell("r0", "0x00000000")]] * 5

    assert _scroll_starts(registers, 2) == [0, 1, 2, 3]


def test_a_short_first_row_still_sizes_every_column():
    read = [RegisterCell("sp", "0x20006a48"), RegisterCell("pc", "main")]
    carried = [RegisterCell(f"r{n}", "~0x00000000", "", False) for n in range(4, 8)]
    name_ws, cell_ws = _column_widths([read, carried])
    assert name_ws == [2, 2, 2, 2]
    assert cell_ws == [14, 14, 14, 14]
