# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Logic coverage for the kernel-object views (no curses rendering)."""

import curses
from dataclasses import replace
from unittest.mock import patch

import pytest

from zview.backend.base import (
    HeapInfo,
    Location,
    MemSlabInfo,
    MsgqInfo,
    MutexInfo,
    MutexState,
    SemaphoreInfo,
    TimerInfo,
    WorkqInfo,
)
from zview.frames import Frame, FrameHistory
from zview.frontend.tui.views.base import SpecialCode, ZViewState, ZViewTUIAttributes
from zview.frontend.tui.views.kernel_object_list import KernelObjectListView
from zview.frontend.tui.views.mem_slab_detail import MemSlabDetailView
from zview.frontend.tui.views.msgq_detail import MsgqDetailView
from zview.frontend.tui.views.mutex_detail import MutexDetailView
from zview.frontend.tui.views.semaphore_detail import SemaphoreDetailView
from zview.frontend.tui.views.timer_detail import TimerDetailView
from zview.frontend.tui.views.workq_detail import WorkqDetailView
from zview.frontend.zview_tui import ZView
from zview.kinds import BY_KEY
from zview.selection import Selection

SEMAPHORE = BY_KEY["semaphores"]
MUTEX = BY_KEY["mutexes"]
MSGQ = BY_KEY["msgqs"]
MEM_SLAB = BY_KEY["mem_slabs"]
HEAP = BY_KEY["heaps"]
WORKQ = BY_KEY["workqs"]


@pytest.fixture
def theme() -> ZViewTUIAttributes:
    return ZViewTUIAttributes.create_mono()


@pytest.fixture
def distinct_theme() -> ZViewTUIAttributes:
    """Theme whose attributes differ, so color assertions mean something."""
    return ZViewTUIAttributes(*range(1, 11))


@pytest.fixture
def controller(app: ZView) -> ZView:
    c = app
    c.core.scraper.available = dict.fromkeys(BY_KEY, True)
    c.status_message = "Running"
    c.core.frames = FrameHistory()
    c.state = ZViewState.KERNEL_OBJECT_LIST_VIEW
    c.select(c.patterns)
    _put(
        c,
        semaphores=[
            SemaphoreInfo(
                name="data_ready", location=Location(0x2000), count=0, limit=4, waiters=("sensor",)
            ),
            SemaphoreInfo(
                name="conn_pool", location=Location(0x2100), count=3, limit=4, waiters=()
            ),
        ],
        mutexes=[
            MutexInfo(name="uart_mutex", location=Location(0x3000), lock_count=0, owner_address=0),
            MutexInfo(
                name="spi_bus",
                location=Location(0x3100),
                lock_count=1,
                owner_address=0x4000,
                owner_name="spi_task",
                waiters=("sensor_task", "logger_task"),
            ),
        ],
        msgqs=[
            MsgqInfo(
                name="sensor_q",
                location=Location(0x4000),
                used_msgs=2,
                max_msgs=8,
                msg_size=16,
                waiters=(),
            ),
        ],
        mem_slabs=[
            MemSlabInfo(
                name="frame_slab",
                location=Location(0x5000),
                num_blocks=16,
                block_size=256,
                num_used=6,
                max_used=11,
                waiters=(),
            ),
        ],
        workqs=[],
    )
    return c


def _put(controller, **groups) -> None:
    """Feed the controller's frame history one frame; a group left out keeps its infos."""
    controller.frames.add(Frame(groups))


def _read_only(view: KernelObjectListView, kind) -> None:
    """Read only ``kind``'s group, as a line such as ``semaphores:*`` leaves it."""
    view.controller.select(Selection(groups=frozenset({kind.key})))


def test_rows_include_every_type(controller, theme):
    _put(controller, heaps=[_heap()])
    view = KernelObjectListView(controller, theme)

    kinds = {kind for kind, _ in view._rows()}

    assert kinds == {SEMAPHORE, MUTEX, MSGQ, MEM_SLAB, HEAP}
    assert len(view._rows()) == 7


def test_semaphore_row_renders_count_and_waiters(controller, theme):
    view = KernelObjectListView(controller, theme)
    sem = controller.frames.latest("semaphores")[0]

    fill, label, waiters, _ = view._info.row_values(SEMAPHORE, sem)

    assert fill == 0.0
    assert label == "0/4"
    assert waiters == "1 (sensor)"


def test_semaphore_row_bar_tracks_the_count(controller, theme):
    view = KernelObjectListView(controller, theme)
    full = SemaphoreInfo(name="s", location=Location(0x1), count=4, limit=4, waiters=())
    half = SemaphoreInfo(name="s", location=Location(0x1), count=2, limit=4, waiters=())
    empty = SemaphoreInfo(name="s", location=Location(0x1), count=0, limit=4, waiters=())

    assert view._info.row_values(SEMAPHORE, full)[0] == 100.0
    assert view._info.row_values(SEMAPHORE, half)[0] == 50.0
    assert view._info.row_values(SEMAPHORE, empty)[0] == 0.0


def test_a_semaphore_before_its_init_reads_as_not_initialized(controller, theme):
    """``k_sem_init`` refuses a zero limit, so a zero one is a struct still unset."""
    view = KernelObjectListView(controller, theme)
    sem = SemaphoreInfo(name="s", location=Location(0x1), count=0, limit=0, waiters=())

    assert view._info.row_values(SEMAPHORE, sem)[:2] == (0.0, "NOT INITIALIZED")


def test_a_semaphore_without_a_limit_shows_its_count_on_an_empty_bar(controller, theme):
    """K_SEM_MAX_LIMIT is UINT_MAX, so a share of it is always about zero."""
    view = KernelObjectListView(controller, theme)
    sem = SemaphoreInfo(name="s", location=Location(0x1), count=14, limit=0xFFFF_FFFF, waiters=())

    assert view._info.row_values(SEMAPHORE, sem)[:2] == (0.0, "14 / unlimited")


def test_unknown_waiters_render_as_a_question_mark(controller, theme):
    """``waiters=None`` renders as ``?``, an empty queue as ``-``."""
    view = KernelObjectListView(controller, theme)
    unknown = SemaphoreInfo(name="s", location=Location(0x1), count=1, limit=1, waiters=None)
    empty = SemaphoreInfo(name="s", location=Location(0x1), count=1, limit=1, waiters=())

    assert view._info.row_values(SEMAPHORE, unknown)[2] == "?"
    assert view._info.row_values(SEMAPHORE, empty)[2] == "-"


def test_free_mutex_row(controller, theme):
    view = KernelObjectListView(controller, theme)

    fill, label, waiters, attr = view._info.row_values(
        MUTEX, controller.frames.latest("mutexes")[0]
    )

    assert fill == 0.0
    assert label == "FREE"
    # The fixture leaves waiters unset, i.e. the queue was not walked.
    assert waiters == "?"
    assert attr == 0


def test_free_mutex_with_an_empty_queue(controller, theme):
    view = KernelObjectListView(controller, theme)
    mutex = MutexInfo(name="m", location=Location(0x1), lock_count=0, owner_address=0, waiters=())

    assert view._info.row_values(MUTEX, mutex)[2] == "-"


def test_contended_mutex_row_names_the_owner(controller, theme):
    view = KernelObjectListView(controller, theme)

    fill, label, waiters, _ = view._info.row_values(MUTEX, controller.frames.latest("mutexes")[1])

    assert fill == 100.0
    assert label.startswith("LOCKED")
    assert "spi_task" in label
    assert waiters.startswith("2 (sensor_task, logger_task")


def test_locked_mutex_with_unknown_owner_shows_the_address(controller, theme):
    view = KernelObjectListView(controller, theme)
    mutex = MutexInfo(
        name="m", location=Location(0x1), lock_count=1, owner_address=0x4000, waiters=()
    )

    assert "0x4000" in view._info.row_values(MUTEX, mutex)[1]


def test_a_busy_work_queue_fills_its_bar_and_counts_its_backlog(controller, distinct_theme):
    view = KernelObjectListView(controller, distinct_theme)
    busy = WorkqInfo(name="q", location=Location(0x1), flags=0b11, pending=("a", "b"), waiters=())

    fill, label, waiters, attr = view._info.row_values(WORKQ, busy)

    assert (fill, label, waiters) == (100.0, "BUSY ● 2 pending", "-")
    assert attr == view._info._busy_attr


def test_an_idle_work_queue_is_empty_and_plain(controller, distinct_theme):
    view = KernelObjectListView(controller, distinct_theme)
    idle = WorkqInfo(name="q", location=Location(0x1), flags=0b01, waiters=())

    assert view._info.row_values(WORKQ, idle) == (0.0, "IDLE", "-", 0)


def test_a_work_queue_names_the_states_its_bar_cannot(controller, distinct_theme):
    """A queue never started, and a walk cut short, say so in the label."""
    view = KernelObjectListView(controller, distinct_theme)
    unstarted = WorkqInfo(name="q", location=Location(0x1), flags=0)
    cut = WorkqInfo(
        name="q", location=Location(0x1), flags=0b11, pending=("a",) * 16, is_pending_truncated=True
    )

    assert view._info.row_values(WORKQ, unstarted)[1] == "NOT STARTED"
    assert view._info.row_values(WORKQ, cut)[1] == "BUSY ● 16+ pending"


def test_a_plugged_work_queue_is_red(controller, distinct_theme):
    """Plugged, it refuses new submissions, the queue's version of full."""
    view = KernelObjectListView(controller, distinct_theme)
    plugged = WorkqInfo(name="q", location=Location(0x1), flags=0b1101, waiters=("drainer",))

    assert view._info.row_values(WORKQ, plugged)[3] == view._info._contended_attr


def test_a_draining_work_queue_is_red_too(controller, distinct_theme):
    """While a drain runs, submissions from other threads are refused."""
    view = KernelObjectListView(controller, distinct_theme)
    draining = WorkqInfo(name="q", location=Location(0x1), flags=0b0101, waiters=("drainer",))

    assert view._info.row_values(WORKQ, draining)[3] == view._info._contended_attr


def test_work_queues_turning_work_away_are_counted_as_refusing(controller, theme):
    _put(
        controller,
        workqs=[
            WorkqInfo(name="plugged", location=Location(0x7000), flags=0b1001, waiters=()),
            WorkqInfo(
                name="draining", location=Location(0x7100), flags=0b0101, waiters=("drainer",)
            ),
            WorkqInfo(name="idle", location=Location(0x7200), flags=0b0001, waiters=()),
        ],
    )
    view = KernelObjectListView(controller, theme)
    _read_only(view, WORKQ)

    assert "3 objects | 2 refusing | 1 with waiters" in view._summary(
        view._rows(), view._only_kind()
    )


def test_a_busy_or_backlogged_work_queue_counts_as_pressure(controller, theme):
    """Like a held mutex, a running queue is in use, and so is one with work waiting."""
    _put(
        controller,
        workqs=[
            WorkqInfo(name="busy", location=Location(0x7000), flags=0b0011, waiters=()),
            WorkqInfo(
                name="backlog", location=Location(0x7100), flags=0b0001, pending=("a",), waiters=()
            ),
            WorkqInfo(name="idle", location=Location(0x7200), flags=0b0001, waiters=()),
            WorkqInfo(name="also_idle", location=Location(0x7300), flags=0b0001, waiters=()),
        ],
    )
    view = KernelObjectListView(controller, theme)
    _read_only(view, WORKQ)

    fill, _, _ = view._aggregate(view._rows(), view._only_kind())

    assert fill == 50.0


def test_work_queues_are_listed_with_the_other_objects(controller, theme):
    _put(controller, workqs=[WorkqInfo(name="bench_workq", location=Location(0x7000), flags=0b01)])
    view = KernelObjectListView(controller, theme)

    assert (WORKQ, controller.frames.latest("workqs")[0]) in view._rows()


def test_enter_on_a_work_queue_opens_its_detail_view(controller, theme):
    """Semaphores are Enter's fallthrough, so a work queue must not reach it."""
    _put(
        controller,
        semaphores=[],
        mutexes=[],
        msgqs=[],
        mem_slabs=[],
        workqs=[WorkqInfo(name="bench_workq", location=Location(0x7000), flags=0b01)],
    )
    controller.detailing = None
    view = KernelObjectListView(controller, theme)

    assert view.handle_input(SpecialCode.NEWLINE) == ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("workqs", 0x7000)


def test_summary_counts_contention(controller, theme):
    view = KernelObjectListView(controller, theme)

    summary = view._summary(view._rows(), view._only_kind())

    assert "6 objects" in summary
    assert "1 contended" in summary
    # Every type counts here, and a contended mutex is one of them.
    assert "2 with waiters" in summary


def test_a_full_queue_counts_as_contended(controller, theme):
    _put(
        controller,
        msgqs=[
            MsgqInfo(
                name="sensor_q",
                location=Location(0x4000),
                used_msgs=8,
                max_msgs=8,
                msg_size=16,
                waiters=(),
            )
        ],
    )
    view = KernelObjectListView(controller, theme)

    assert "2 contended" in view._summary(view._rows(), view._only_kind())


def test_an_exhausted_slab_counts_as_contended(controller, theme):
    _put(
        controller,
        mem_slabs=[
            MemSlabInfo(
                name="frame_slab",
                location=Location(0x5000),
                num_blocks=16,
                block_size=256,
                num_used=16,
                max_used=16,
                waiters=(),
            )
        ],
    )
    view = KernelObjectListView(controller, theme)

    assert "2 contended" in view._summary(view._rows(), view._only_kind())


def test_summary_flags_unobservable_wait_queues(controller, theme):
    controller.core.build = replace(controller.core.build, is_waitq_walkable=False)
    view = KernelObjectListView(controller, theme)

    assert "not observable" in view._summary(view._rows(), view._only_kind())


def test_empty_message_tells_an_empty_kind_from_groups_turned_off(controller, theme):
    view = KernelObjectListView(controller, theme)
    _put(controller, semaphores=[], mutexes=[], msgqs=[], mem_slabs=[])

    controller.core.scraper.available = {"threads": True, "semaphores": True}
    assert "No ALL objects." in view._empty_message("ALL")

    controller.core.scraper.available = {"threads": True, "semaphores": False}
    assert "Press / to edit the patterns" in view._empty_message("ALL")


def test_enter_on_a_mutex_opens_the_detail_view(controller, theme):
    view = KernelObjectListView(controller, theme)
    _read_only(view, MUTEX)
    view.cursor = 0

    target = view._rows()[0][1]
    state = view.handle_input(SpecialCode.NEWLINE)

    assert state == ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("mutexes", target.address)


def test_enter_on_a_semaphore_opens_its_detail_view(controller, theme):
    view = KernelObjectListView(controller, theme)
    _read_only(view, SEMAPHORE)
    view.cursor = 0

    target = view._rows()[0][1]
    state = view.handle_input(SpecialCode.NEWLINE)

    assert state == ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("semaphores", target.address)


def test_enter_on_an_empty_list_is_a_no_op(controller, theme):
    _put(controller, semaphores=[], mutexes=[], msgqs=[], mem_slabs=[])
    view = KernelObjectListView(controller, theme)

    assert view.handle_input(SpecialCode.NEWLINE) is None


def test_k_returns_to_the_thread_list(controller, theme):
    view = KernelObjectListView(controller, theme)

    assert view.handle_input(SpecialCode.KERNEL_OBJECTS) == ZViewState.THREAD_LIST_VIEW


def test_quit_stops_the_controller(controller, theme):
    view = KernelObjectListView(controller, theme)

    view.handle_input(SpecialCode.QUIT)

    assert controller.is_running is False


def test_footer_lists_the_view_bindings(controller, theme):
    view = KernelObjectListView(controller, theme)
    parts = [p.strip() for p in view._footer_hint().rstrip().split("|")]

    assert parts[0] == "Help: ?"
    assert "Detail: <Enter>" in parts
    assert parts[-1] == "…"


def test_mutex_detail_finds_its_target(controller, theme):
    controller.detailing = ("mutexes", 0x3100)
    view = MutexDetailView(controller, theme)

    assert view._target().name == "spi_bus"


def test_mutex_detail_target_absent(controller, theme):
    """A target absent from the current frame resolves to None."""
    controller.detailing = ("mutexes", 0xDEAD)
    view = MutexDetailView(controller, theme)

    assert view._target() is None

    controller.detailing = None
    assert view._target() is None


@pytest.mark.parametrize(
    "key",
    (curses.KEY_LEFT, SpecialCode.KERNEL_OBJECTS, SpecialCode.NEWLINE, 27),
)
def test_mutex_detail_returns_to_the_list(controller, theme, key):
    view = MutexDetailView(controller, theme)

    assert view.handle_input(key) == ZViewState.KERNEL_OBJECT_LIST_VIEW


def test_columns_size_to_their_content(controller, theme):
    """Name and metric columns grow to fit the longest value they hold."""
    long_name = "log_process_thread_semaphore_x"
    _put(
        controller,
        mutexes=[
            MutexInfo(name=long_name, location=Location(0x3000), lock_count=0, owner_address=0)
        ],
    )
    view = KernelObjectListView(controller, theme)
    schema = list(KernelObjectListView.SCHEMA.values())

    widths = view.compute_widths(200, [obj.name for _, obj in view._rows()])

    assert widths[0] == schema[0]
    assert widths[3] == schema[3]
    assert widths[1] == len(long_name) + 1
    # The bar column absorbs the spare width.
    assert sum(widths) + len(widths) - 1 == 199


def test_short_names_keep_the_schema_width(controller, theme):
    view = KernelObjectListView(controller, theme)

    widths = view.compute_widths(200, [obj.name for _, obj in view._rows()])

    assert widths[1] == KernelObjectListView.SCHEMA["Name"]


def test_name_column_is_capped(controller, theme):
    _put(
        controller,
        mutexes=[
            MutexInfo(name="m" * 80, location=Location(0x3000), lock_count=0, owner_address=0)
        ],
    )
    view = KernelObjectListView(controller, theme)

    widths = view.compute_widths(300, [obj.name for _, obj in view._rows()])

    assert widths[1] == KernelObjectListView._MAX_NAME


def test_columns_shrink_to_fit_the_minimum_terminal(controller, theme):
    """At the TUI's 85-column minimum the row fits, and no column goes below schema."""
    _put(
        controller,
        mutexes=[
            MutexInfo(
                name="a_long_mutex_name_here",
                location=Location(0x3000),
                lock_count=4,
                owner_address=0x4000,
                owner_name="a_long_owner_thread_name",
                waiters=("waiter_one", "waiter_two"),
            )
        ],
    )
    view = KernelObjectListView(controller, theme)
    schema = list(KernelObjectListView.SCHEMA.values())

    names = [obj.name for _, obj in view._rows()]
    wide = view.compute_widths(200, names)
    narrow = view.compute_widths(85, names)

    assert all(w >= f for w, f in zip(narrow, schema, strict=True))
    # Only the bar column changes with the terminal width.
    assert narrow[2] < wide[2]
    assert narrow[:2] == wide[:2]
    assert narrow[3] == wide[3]


@pytest.mark.parametrize(
    ("presses", "expected_column"),
    [(0, 0), (1, 1), (2, 3), (3, 2), (4, 0)],
)
def test_sort_indicator_tracks_the_sorted_column(controller, theme, presses, expected_column):
    """The arrow marks the column the active sort key orders by."""
    view = KernelObjectListView(controller, theme)
    for _ in range(presses):
        view.handle_input(SpecialCode.SORT)

    assert view._sort_columns[view._current_sort_idx] == expected_column


def test_the_last_sort_key_orders_every_type_by_its_bar(controller, theme):
    """One key for how full a thing is, whatever the thing counts."""
    _put(controller, heaps=[_heap(free=0, used=4096)])
    view = KernelObjectListView(controller, theme)
    for _ in range(3):
        view.handle_input(SpecialCode.SORT)

    fills = [view._info.row_values(kind, obj)[0] for kind, obj in view._rows()]

    assert fills == sorted(fills)
    assert fills[-1] == pytest.approx(100.0)


def test_a_wide_terminal_puts_the_queue_beside_the_graph(controller, theme):
    view = SemaphoreDetailView(controller, theme)

    panels = view._panels(height=24, width=200, top=6)

    assert panels.graph_w == 200 - view._QUEUE_WIDTH
    assert panels.queue_x == panels.graph_w
    assert panels.queue_w == view._QUEUE_WIDTH
    # Both take every row left, which is what the graph wants and what fits names.
    assert panels.graph_h == panels.queue_h == 24 - 2 - 6
    assert panels.queue_y == 6


def test_a_short_terminal_still_leaves_both_panels_a_border(controller, theme):
    """Three rows is the least a box can be drawn in."""
    view = SemaphoreDetailView(controller, theme)

    panels = view._panels(height=10, width=60, top=6)

    assert panels.graph_h >= 3
    assert panels.queue_h >= 3


class _StubWin:
    """curses window stand-in recording ``(row, col, text)`` writes."""

    def __init__(self, height: int = 24, width: int = 209):
        self._h, self._w = height, width
        self.writes: list[tuple[int, int, str]] = []
        self.styled: list[tuple[int, int, str, int]] = []

    def getmaxyx(self):
        return self._h, self._w

    def addstr(self, y: int, x: int, text: str, attr: int = 0):
        assert 0 <= y < self._h, f"row {y} outside height {self._h}"
        assert 0 <= x < self._w, f"col {x} outside width {self._w}"
        assert x + len(text) <= self._w, f"row {y} overruns width: {x}+{len(text)} > {self._w}"
        if y == self._h - 1 and x + len(text) == self._w:
            raise curses.error("addwstr() returned ERR")
        self.writes.append((y, x, text))
        self.styled.append((y, x, text, attr))

    def erase(self): ...
    def refresh(self): ...
    def attron(self, attr): ...
    def attroff(self, attr): ...
    def move(self, y, x): ...
    def clrtoeol(self): ...
    def hline(self, y: int, x: int, ch: int, n: int):
        assert 0 <= y < self._h, f"row {y} outside height {self._h}"
        assert x + n <= self._w, f"row {y} overruns width: {x}+{n} > {self._w}"

    def getbkgd(self):
        return 0


def _row_columns(win: _StubWin, row: int) -> list[int]:
    return [x for y, x, _ in win.writes if y == row]


def _free_lock() -> MutexInfo:
    return MutexInfo(name="bench_lock", location=Location(0x3000), lock_count=0, owner_address=0)


def _held_lock() -> MutexInfo:
    return MutexInfo(
        name="bench_lock",
        location=Location(0x3000),
        lock_count=1,
        owner_address=0x4000,
        owner_name="lock_owner_id",
        waiters=("lock_waiter_id",),
    )


def test_columns_hold_position_when_a_row_changes_state(controller, theme):
    """A mutex flipping FREE/LOCKED must not shift the table sideways."""
    if not hasattr(curses, "ACS_S3"):  # only defined after curses init
        curses.ACS_S3 = ord("-")

    view = KernelObjectListView(controller, theme)
    _put(controller, semaphores=[])

    _put(controller, mutexes=[_free_lock()])
    free_win = _StubWin()
    view.render(free_win, 24, 209)

    _put(controller, mutexes=[_held_lock()])
    held_win = _StubWin()
    view.render(held_win, 24, 209)

    free_cols = _row_columns(free_win, 4)
    held_cols = _row_columns(held_win, 4)

    # Type, name and the bar all start at the same column, and so does the
    # waiters column on the right; only the bar's centered caption moves with
    # the text it holds.
    assert free_cols[:4] == held_cols[:4]
    assert free_cols[-1] == held_cols[-1]
    assert _row_columns(free_win, 1) == _row_columns(held_win, 1)


def test_table_fills_a_wide_terminal(controller, theme):
    """The metric column absorbs the spare width instead of leaving a gap."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    view = KernelObjectListView(controller, theme)
    win = _StubWin(width=209)
    view.render(win, 24, 209)

    widest = max(x + len(text) for y, x, text in win.writes if y >= 4)
    assert widest > 150


def test_row_color_reaches_the_bar(controller, distinct_theme):
    """A contended mutex colors its bar, not just its cells."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    view = KernelObjectListView(controller, distinct_theme)
    _put(controller, semaphores=[], msgqs=[], mem_slabs=[], mutexes=[_held_lock()])

    drawn: list[int | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        drawn.append(attr)
    )

    view.render(_StubWin(), 24, 209)

    # Aggregate row first, then the contended mutex row.
    assert drawn[-1] == view._info._contended_attr


def test_cursor_does_not_recolor_the_bar(controller, distinct_theme):
    """Selection marks the name, never the bar: its track must stay readable."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    view = KernelObjectListView(controller, distinct_theme)
    _put(controller, semaphores=[], msgqs=[], mem_slabs=[], mutexes=[_held_lock()])
    view.cursor = 0

    drawn: list[int | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        drawn.append(attr)
    )

    view.render(_StubWin(), 24, 209)

    assert view._info._selected_attr not in drawn
    assert drawn[-1] == view._info._contended_attr


def test_default_sort_groups_by_type_then_name(controller, theme):
    """Rows open grouped by type, alphabetical inside each group."""
    view = KernelObjectListView(controller, theme)

    assert [(kind, obj.name) for kind, obj in view._rows()] == [
        (MSGQ, "sensor_q"),
        (MUTEX, "spi_bus"),
        (MUTEX, "uart_mutex"),
        (SEMAPHORE, "conn_pool"),
        (SEMAPHORE, "data_ready"),
        (MEM_SLAB, "frame_slab"),
    ]


def _lock_with(waiters: tuple[str, ...]) -> MutexInfo:
    return MutexInfo(
        name="bench_lock",
        location=Location(0x3000),
        lock_count=1,
        owner_address=0x4000,
        owner_name="lock_owner_id",
        waiters=waiters,
    )


def _mutex_in(state: MutexState) -> MutexInfo:
    """A mutex whose derived state is ``state``."""
    rows = {
        MutexState.FREE: _free_lock(),
        MutexState.LOCKED: _lock_with(()),
        MutexState.CONTENDED: _lock_with(("lock_waiter_id",)),
    }
    return rows[state]


def _feed(controller, group: str, row, field: str, values) -> None:
    """One frame per value, the row's ``field`` set to it, oldest first."""
    for value in values:
        _put(controller, **{group: [replace(row, **{field: value})]})


def test_detail_layout_holds_as_the_wait_queue_grows(controller, theme):
    """The strip and the state lines stay put however many threads are queued."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mutexes", 0x3000)
    view = MutexDetailView(controller, theme)

    rows_by_size = []
    for size in (0, 1, 5):
        controller.core.frames = FrameHistory()
        for state in (MutexState.CONTENDED, MutexState.FREE):
            _put(controller, mutexes=[_mutex_in(state)])
        _put(controller, mutexes=[_lock_with(tuple(f"waiter_{i}" for i in range(size)))])
        win = _StubWin()
        view.render(win, 24, 209)
        # Row of every line that is not part of the wait queue section.
        rows_by_size.append([y for y, _, _ in win.writes if y < MutexDetailView._QUEUE_ROW])

    assert rows_by_size[0] == rows_by_size[1] == rows_by_size[2]


def test_contention_strip_colors_contended_frames(controller, distinct_theme):
    """Contended frames are red in the strip, held-alone frames busy, free plain."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mutexes", 0x3000)
    controller.core.frames = FrameHistory()
    for state in (
        MutexState.FREE,
        MutexState.FREE,
        MutexState.CONTENDED,
        MutexState.CONTENDED,
        MutexState.LOCKED,
        MutexState.LOCKED,
    ):
        _put(controller, mutexes=[_mutex_in(state)])
    view = MutexDetailView(controller, distinct_theme)

    win = _StubWin()
    view.render(win, 24, 209)

    strip = [
        (text, attr)
        for y, _, text, attr in win.styled
        if y == MutexDetailView._HISTORY_ROW + 1 and text.strip()
    ]
    assert (view.CONTENDED_MARK * 2, view._contended_attr) in strip
    assert (view.LOCKED_MARK * 2, view._busy_attr) in strip
    assert (view.FREE_MARK * 2, 0) in strip


def test_count_graph_is_colored_while_threads_wait(controller, distinct_theme):
    """The count graph turns busy-colored only when the queue is non-empty."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("semaphores", 0x2000)
    view = SemaphoreDetailView(controller, distinct_theme)

    queued = SemaphoreInfo(
        name="s", location=Location(0x2000), count=0, limit=4, waiters=("taker",)
    )
    idle = SemaphoreInfo(name="s", location=Location(0x2000), count=4, limit=4, waiters=())
    _feed(controller, "semaphores", queued, "count", [0, 1, 2])

    drawn: list[int] = []
    view._draw_count_graph = lambda stdscr, width, sem, graph_height: drawn.append(
        view._busy_attr if sem.waiters else 0
    )

    for sem in (queued, idle):
        _put(controller, semaphores=[sem])
        view.render(_StubWin(), 24, 209)

    assert drawn == [view._busy_attr, 0]


def test_count_graph_plots_one_column_per_sample(controller, theme):
    """More points than columns would let the graph average and reshape them."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    width = 60
    controller.detailing = ("semaphores", 0x2000)
    sem = SemaphoreInfo(name="s", location=Location(0x2000), count=2, limit=4, waiters=())
    _feed(controller, "semaphores", sem, "count", range(500))
    view = SemaphoreDetailView(controller, theme)

    plotted: list[list[int]] = []
    with patch(
        "zview.frontend.tui.views.semaphore_detail.TUIGraph.draw",
        lambda self, stdscr, y, x, h, w, **kwargs: plotted.append(kwargs["points"]),
    ):
        view.render(_StubWin(width=width), 24, width)

    assert len(plotted[0]) == width - 2
    # The tail of the history, in order, not a resampling of all of it.
    assert plotted[0] == list(range(500))[-(width - 2) :]


def _scaled_count_graph(controller, theme, sem: SemaphoreInfo, history: list[int]):
    """``(subtitle, y scale)`` of the count graph, and the info boxes drawn beside it."""
    controller.detailing = ("semaphores", sem.address)
    _feed(controller, "semaphores", sem, "count", history)
    view = SemaphoreDetailView(controller, theme)

    from zview.frontend.tui.widgets import TUIGraph

    built: list[tuple] = []

    def recording_graph(title, subtitle, limits, attr):
        built.append((subtitle, limits))
        return TUIGraph(title, subtitle, limits, attr)

    with patch("zview.frontend.tui.views.semaphore_detail.TUIGraph", recording_graph):
        win = _render(view)

    return built[0], [text for _, _, text in win.writes]


def test_a_count_graph_without_a_limit_scales_to_the_highest_count(controller, theme):
    """Scaled to UINT_MAX, every count would sit on the bottom row."""
    sem = SemaphoreInfo(name="s", location=Location(0x2000), count=9, limit=0xFFFF_FFFF, waiters=())

    graph, drawn = _scaled_count_graph(controller, theme, sem, [3, 14, 9])

    assert graph == ("unlimited", (0, 14))
    assert any(text.strip() == "unlimited" for text in drawn)
    assert not any("4294967295" in text for text in drawn)


def test_a_count_graph_before_the_init_names_it_and_draws_no_limit(controller, theme):
    sem = SemaphoreInfo(name="s", location=Location(0x2000), count=0, limit=0, waiters=())

    graph, drawn = _scaled_count_graph(controller, theme, sem, [0, 0])

    assert graph[1] == (0, 1)
    assert any(text.strip() == "not initialized" for text in drawn)


def test_history_legend_marks_match_the_strip_colors(controller, distinct_theme):
    """The legend's marks are the key to the strip, so they carry the same colors."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mutexes", 0x3000)
    _put(controller, mutexes=[_mutex_in(MutexState.CONTENDED)])
    view = MutexDetailView(controller, distinct_theme)

    win = _StubWin()
    view.render(win, 24, 209)

    legend_row = MutexDetailView._HISTORY_ROW + MutexDetailView._HISTORY_HEIGHT - 1
    for state, mark_x in view.legend_mark_columns().items():
        assert (legend_row, mark_x, view.MARKS[state], view._mark_attrs[state]) in win.styled


@pytest.mark.parametrize("queued", (0, 1, 40, 400))
@pytest.mark.parametrize(("height", "width"), ((14, 85), (24, 100), (57, 209)))
def test_views_hold_a_waiter_burst_at_any_terminal_size(controller, theme, queued, height, width):
    """A queue longer than its panel is truncated, never drawn past the frame."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    waiters = tuple(f"waiter_number_{i}" for i in range(queued))
    controller.detailing = ("mutexes", 0x3000)
    controller.detailing = ("semaphores", 0x2000)
    sem = SemaphoreInfo(
        name="bench_slots", location=Location(0x2000), count=2, limit=4, waiters=waiters
    )
    for _ in range(500):
        _put(controller, mutexes=[_lock_with(waiters)])
    _feed(controller, "semaphores", sem, "count", [*range(499), 2])

    for view_type in (MutexDetailView, SemaphoreDetailView, KernelObjectListView):
        win = _StubWin(height=height, width=width)
        view_type(controller, theme).render(win, height, width)

        assert win.writes, f"{view_type.__name__} drew nothing at {width}x{height}"
        assert max(y for y, _, _ in win.writes) < height


def test_wait_queue_truncation_covers_the_row_it_replaces(controller, theme):
    """The `... N more` line lands on a waiter row, so it is padded over it."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mutexes", 0x3000)
    _put(controller, mutexes=[_lock_with(tuple(f"waiter_number_{i}" for i in range(40)))])
    view = MutexDetailView(controller, theme)

    win = _StubWin(height=20, width=85)
    view.render(win, 20, 85)

    more = next(text for _, _, text in win.writes if text.startswith("... "))
    assert len(more) == 85 - 4


@pytest.mark.parametrize(
    ("step", "expected_type", "expected_label"),
    (
        (None, "ALL", "All Objects"),
        (SEMAPHORE, SEMAPHORE.label, "All Semaphores"),
        (MUTEX, MUTEX.label, "All Mutexes"),
    ),
)
def test_the_aggregate_row_is_labelled_by_the_one_kind_read(
    controller, theme, step, expected_type, expected_label
):
    """The row sums the objects listed, so it must not claim to sum them all."""
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    view = KernelObjectListView(controller, theme)
    if step is not None:
        _read_only(view, step)

    win = _StubWin()
    view.render(win, 24, 209)

    row = [text for y, _, text in win.writes if y == 2]
    assert expected_type in row[0]
    assert expected_label in row[1]


def test_msgq_row_shows_fill_and_message_size(controller, theme):
    view = KernelObjectListView(controller, theme)

    fill, label, waiters, attr = view._info.row_values(MSGQ, controller.frames.latest("msgqs")[0])

    assert fill == 25.0
    assert label == "2/8 × 16B"
    assert waiters == "-"
    assert attr == 0


def test_a_full_queue_reads_as_contention(controller, distinct_theme):
    """A full queue blocks its senders, so it carries the contended color."""
    view = KernelObjectListView(controller, distinct_theme)
    full = MsgqInfo(
        name="q", location=Location(0x1), used_msgs=4, max_msgs=4, msg_size=8, waiters=()
    )
    queued = MsgqInfo(
        name="q", location=Location(0x1), used_msgs=0, max_msgs=4, msg_size=8, waiters=("rx",)
    )
    idle = MsgqInfo(
        name="q", location=Location(0x1), used_msgs=1, max_msgs=4, msg_size=8, waiters=()
    )

    assert view._info.row_values(MSGQ, full)[3] == distinct_theme.ERROR
    assert view._info.row_values(MSGQ, queued)[3] == distinct_theme.PROGRESS_BAR_MEDIUM
    assert view._info.row_values(MSGQ, idle)[3] == 0


def test_a_zero_capacity_queue_row_does_not_divide_by_zero(controller, theme):
    view = KernelObjectListView(controller, theme)
    msgq = MsgqInfo(
        name="q", location=Location(0x1), used_msgs=0, max_msgs=0, msg_size=4, waiters=()
    )

    assert view._info.row_values(MSGQ, msgq)[0] == 0.0


def test_enter_on_a_queue_opens_its_detail_view(controller, theme):
    view = KernelObjectListView(controller, theme)
    _read_only(view, MSGQ)
    view.cursor = 0

    target = view._rows()[0][1]
    state = view.handle_input(SpecialCode.NEWLINE)

    assert state == ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("msgqs", target.address)


def test_the_queue_detail_plots_its_depth_against_capacity(controller, distinct_theme):
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("msgqs", 0x4000)
    _feed(controller, "msgqs", controller.frames.latest("msgqs")[0], "used_msgs", [0, 1, 2, 3])
    view = MsgqDetailView(controller, distinct_theme)

    win = _StubWin()
    view.render(win, 24, 209)

    drawn = " ".join(text for _, _, text in win.writes)
    assert "0 to 8 messages" in drawn
    assert "16 B" in drawn
    assert "0x4000" in drawn


def test_the_queue_detail_says_when_the_queue_is_gone(controller, theme):
    controller.detailing = ("msgqs", 0x9999)
    view = MsgqDetailView(controller, theme)

    win = _StubWin()
    view.render(win, 24, 209)

    assert any("no longer being reported" in text for _, _, text in win.writes)


def _busy_workq(**fields) -> WorkqInfo:
    """``bench_workq`` running a handler with two items behind it."""
    values = {
        "name": "bench_workq",
        "location": Location(0x7000),
        "flags": 0b0011,
        "pending": ("tick_work (work_handler)", "trail_work (work_handler)"),
        "thread_name": "bench_workq",
        "waiters": (),
    }
    return WorkqInfo(**(values | fields))


def test_the_work_queue_detail_shows_thread_flags_and_backlog(controller, theme):
    busy = _busy_workq()
    _feed(controller, "workqs", busy, "pending", [busy.pending[:n] for n in (0, 1, 2)])
    controller.detailing = ("workqs", 0x7000)
    view = WorkqDetailView(controller, theme)

    drawn = " ".join(text for _, _, text in _render(view).writes)

    assert "started,busy" in drawn
    assert "0 to 2 pending" in drawn
    assert "trail_work (work_handler)" in drawn


def test_pending_items_sit_above_the_drain_waiters(controller, theme):
    """The drain waiters take a third of the 16 side rows, the items the rest."""
    _put(controller, workqs=[_busy_workq(waiters=("drainer",))])
    controller.detailing = ("workqs", 0x7000)
    view = WorkqDetailView(controller, theme)

    writes = _render(view, height=24, width=209).writes

    assert [(y, x) for y, x, t in writes if t.startswith("┌Pending")] == [(6, 169)]
    assert [(y, x) for y, x, t in writes if t.startswith("┌Drain waiters")] == [(17, 169)]
    assert any("drainer" in t for y, _, t in writes if y > 17)


def test_a_cut_walk_ends_the_pending_panel_in_an_ellipsis(controller, theme):
    _put(controller, workqs=[_busy_workq(is_pending_truncated=True)])
    controller.detailing = ("workqs", 0x7000)
    view = WorkqDetailView(controller, theme)

    assert any(t == "└─ ..." for _, _, t in _render(view).writes)


def test_a_short_column_gives_the_pending_items_all_of_it(controller, theme):
    """Four side rows cannot hold two boxes, and the header row names the waiters."""
    _put(controller, workqs=[_busy_workq()])
    controller.detailing = ("workqs", 0x7000)
    view = WorkqDetailView(controller, theme)

    writes = _render(view, height=12, width=209).writes

    assert any(t.startswith("┌Pending") for _, _, t in writes)
    assert not any(t.startswith("┌Drain waiters") for _, _, t in writes)


def test_the_work_queue_detail_says_when_the_queue_is_gone(controller, theme):
    controller.detailing = ("workqs", 0x9999)
    view = WorkqDetailView(controller, theme)

    assert any("no longer being reported" in t for _, _, t in _render(view).writes)


def test_mem_slab_row_shows_usage_block_size_and_peak(controller, theme):
    view = KernelObjectListView(controller, theme)

    fill, label, waiters, attr = view._info.row_values(
        MEM_SLAB, controller.frames.latest("mem_slabs")[0]
    )

    assert fill == 37.5
    assert label == "6/16 × 256B"
    assert waiters == "-"
    assert attr == 0


def test_the_peak_is_marked_on_the_bar(controller, theme):
    """The peak is a position on the track, not a number beside the label."""
    view = KernelObjectListView(controller, theme)
    view._info.set_field_widths(5, 24, 22, 30)

    marks: list[float | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        marks.append(mark)
    )

    win = _StubWin()
    view._info.draw(win, 4, 0, MEM_SLAB, controller.frames.latest("mem_slabs")[0])

    # 11 of 16 blocks at its peak.
    assert marks == [pytest.approx(68.75)]


def test_a_slab_that_never_allocated_gets_no_mark(controller, theme):
    """A peak of nothing sits at the track's start, where it reads as an artifact."""
    view = KernelObjectListView(controller, theme)
    view._info.set_field_widths(5, 24, 22, 30)
    untouched = MemSlabInfo(
        name="pool",
        location=Location(0x1),
        num_blocks=4,
        block_size=44,
        num_used=0,
        max_used=0,
        waiters=(),
    )

    marks: list[float | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        marks.append(mark)
    )

    view._info.draw(_StubWin(), 4, 0, MEM_SLAB, untouched)

    assert marks == [None]


def test_a_slab_without_a_tracked_peak_gets_no_mark(controller, theme):
    view = KernelObjectListView(controller, theme)
    view._info.set_field_widths(5, 24, 22, 30)
    slab = MemSlabInfo(
        name="s", location=Location(0x1), num_blocks=8, block_size=64, num_used=2, waiters=()
    )

    marks: list[float | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        marks.append(mark)
    )

    view._info.draw(_StubWin(), 4, 0, MEM_SLAB, slab)

    assert marks == [None]
    assert view._info.row_values(MEM_SLAB, slab)[1] == "2/8 × 64B"


def test_an_exhausted_slab_reads_as_contention(controller, distinct_theme):
    """Every block is out, so the next allocation blocks."""
    view = KernelObjectListView(controller, distinct_theme)
    out = MemSlabInfo(
        name="s", location=Location(0x1), num_blocks=4, block_size=32, num_used=4, waiters=()
    )
    waited = MemSlabInfo(
        name="s",
        location=Location(0x1),
        num_blocks=4,
        block_size=32,
        num_used=2,
        waiters=("worker",),
    )
    idle = MemSlabInfo(
        name="s", location=Location(0x1), num_blocks=4, block_size=32, num_used=1, waiters=()
    )

    assert view._info.row_values(MEM_SLAB, out)[3] == distinct_theme.ERROR
    assert view._info.row_values(MEM_SLAB, waited)[3] == distinct_theme.PROGRESS_BAR_MEDIUM
    assert view._info.row_values(MEM_SLAB, idle)[3] == 0


def test_enter_on_a_slab_opens_its_detail_view(controller, theme):
    view = KernelObjectListView(controller, theme)
    _read_only(view, MEM_SLAB)
    view.cursor = 0

    target = view._rows()[0][1]
    state = view.handle_input(SpecialCode.NEWLINE)

    assert state == ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("mem_slabs", target.address)


def test_the_slab_detail_plots_usage_and_names_the_peak(controller, distinct_theme):
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mem_slabs", 0x5000)
    _feed(controller, "mem_slabs", controller.frames.latest("mem_slabs")[0], "num_used", [1, 3, 6])
    view = MemSlabDetailView(controller, distinct_theme)

    win = _StubWin()
    view.render(win, 24, 209)

    drawn = " ".join(text for _, _, text in win.writes)
    assert "0 to 16 blocks, peak 11" in drawn
    assert "11/16 blocks" in drawn
    assert "256 B (4096 B total)" in drawn


def test_the_slab_detail_says_when_the_peak_is_not_tracked(controller, distinct_theme):
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    controller.detailing = ("mem_slabs", 0x5000)
    _put(
        controller,
        mem_slabs=[
            MemSlabInfo(
                name="frame_slab",
                location=Location(0x5000),
                num_blocks=16,
                block_size=256,
                num_used=6,
            )
        ],
    )
    view = MemSlabDetailView(controller, distinct_theme)

    win = _StubWin()
    view.render(win, 24, 209)

    drawn = " ".join(text for _, _, text in win.writes)
    assert MemSlabDetailView._UNTRACKED in drawn
    assert "peak" not in drawn


def _heap(
    name: str = "bench_heap",
    *,
    free: int = 1536,
    used: int = 2560,
    peak: int = 2816,
    waiters: tuple[str, ...] = (),
) -> HeapInfo:
    total = free + used
    return HeapInfo(
        name=name,
        location=Location(0x6000),
        free_bytes=free,
        allocated_bytes=used,
        max_allocated_bytes=peak,
        usage_percent=(used / total * 100.0) if total else 0.0,
        chunks=None,
        waiters=waiters,
    )


def test_an_allocator_filter_counts_exhaustion_not_contention(controller, theme):
    _put(controller, heaps=[_heap(free=0)])
    view = KernelObjectListView(controller, theme)
    _read_only(view, HEAP)

    summary = view._summary(view._rows(), view._only_kind())

    assert "1 exhausted" in summary
    assert "contended" not in summary


def test_a_heap_row_reads_bytes_out_over_its_size(controller, theme):
    view = KernelObjectListView(controller, theme)

    fill, label, waiters, attr = view._info.row_values(HEAP, _heap())

    assert label == "2560/4096B"
    assert fill == pytest.approx(62.5)
    assert waiters == "-"
    assert attr == 0


def test_a_heap_with_nothing_free_carries_the_contended_color(controller, theme):
    view = KernelObjectListView(controller, theme)

    _, _, _, attr = view._info.row_values(HEAP, _heap(free=0, used=4096))

    assert attr == view._info._contended_attr


def test_a_heap_with_a_thread_waiting_for_memory_reads_busy(controller, theme):
    view = KernelObjectListView(controller, theme)

    _, _, waiters, attr = view._info.row_values(HEAP, _heap(waiters=("worker",)))

    assert waiters.startswith("1")
    assert attr == view._info._busy_attr


def test_a_heap_marks_its_most_bytes_out_on_the_bar(controller, theme):
    """The bar is allocated over the heap's size, and so is its peak."""
    view = KernelObjectListView(controller, theme)
    view._info.set_field_widths(5, 24, 22, 30)

    marks: list[float | None] = []
    view._info.state_bar.draw = lambda stdscr, y, x, pct, label=None, attr=None, mark=None: (
        marks.append(mark)
    )

    view._info.draw(_StubWin(), 4, 0, HEAP, _heap())

    # 2816 of 4096 bytes at its peak.
    assert marks == [pytest.approx(68.75)]


def test_enter_on_a_heap_opens_its_own_view(controller, theme):
    _put(controller, heaps=[_heap()])
    view = KernelObjectListView(controller, theme)
    _read_only(view, HEAP)

    state = view.handle_input(SpecialCode.NEWLINE)

    assert state is ZViewState.OBJECT_DETAIL_VIEW
    assert controller.detailing == ("heaps", 0x6000)


def _render(view, height: int = 24, width: int = 209) -> _StubWin:
    """Render one frame into a stub window, with the theme's real attributes."""
    win = _StubWin(height, width)
    view.render(win, height, width)
    return win


def test_the_queue_is_drawn_in_its_own_column_beside_the_graph(controller, theme):
    controller.detailing = ("semaphores", 0x2000)
    _feed(controller, "semaphores", controller.frames.latest("semaphores")[0], "count", [0, 1, 2])
    view = SemaphoreDetailView(controller, theme)

    win = _render(view)

    queue_col = 209 - view._QUEUE_WIDTH
    titles = [(y, x) for y, x, text in win.writes if text.startswith("┌Wait queue")]
    assert titles and all(x == queue_col for _, x in titles)
    # The waiter list sits in that column, not under the graph.
    assert any(x == queue_col + 2 and "sensor" in text for _, x, text in win.writes)


def test_a_narrow_terminal_draws_the_queue_under_the_graph(controller, theme):
    controller.detailing = ("semaphores", 0x2000)
    _feed(controller, "semaphores", controller.frames.latest("semaphores")[0], "count", [0, 1, 2])
    view = SemaphoreDetailView(controller, theme)

    win = _render(view, height=24, width=70)

    titles = [(y, x) for y, x, text in win.writes if text.startswith("┌Wait queue")]
    assert titles and all(x == 0 for _, x in titles)
    assert titles[0][0] > view._GRAPH_ROW


def test_a_detail_view_names_where_the_object_is_declared(controller, theme):
    site = ("/home/dev/ws/app/src/main.c", 264)
    _put(
        controller, semaphores=[SemaphoreInfo("data_ready", Location(0x2000, site=site), 0, 4, ())]
    )
    controller.detailing = ("semaphores", 0x2000)
    view = SemaphoreDetailView(controller, theme)

    win = _render(view)

    assert any("app/src/main.c:264 (0x2000)" in text for _, _, text in win.writes)


def test_a_detail_view_falls_back_to_the_address(controller, theme):
    """An object the ELF has no site for keeps the address it always showed."""
    controller.detailing = ("semaphores", 0x2000)
    view = SemaphoreDetailView(controller, theme)

    win = _render(view)

    assert any(text.startswith("0x2000") for _, _, text in win.writes)


def test_the_timer_strip_marks_each_frame_running_or_stopped(controller, theme):
    if not hasattr(curses, "ACS_S3"):
        curses.ACS_S3 = ord("-")

    timer = TimerInfo("bench_oneshot", Location(0x7000), False, 0, 0, None, None, waiters=())
    _feed(controller, "timers", timer, "is_running", [False, True, True, False])
    controller.detailing = ("timers", 0x7000)

    win = _render(TimerDetailView(controller, theme))

    strip_row = TimerDetailView._STRIP_ROW + 1
    assert (strip_row, 2, "·●●·") in win.writes
