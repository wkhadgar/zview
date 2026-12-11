# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-string coverage for TUI footer rendering."""

from unittest.mock import MagicMock

import pytest

from zview.frontend.tui.views.base import BaseStateView, Keybind, ZViewTUIAttributes
from zview.frontend.tui.views.fatal_error import FatalErrorView
from zview.frontend.tui.views.heap_detail import HeapDetailView
from zview.frontend.tui.views.thread_detail import ThreadDetailView
from zview.frontend.tui.views.thread_list import ThreadListView
from zview.frontend.zview_tui import ZView
from zview.selection import Selection


@pytest.fixture
def theme() -> ZViewTUIAttributes:
    return ZViewTUIAttributes.create_mono()


@pytest.fixture
def controller(app: ZView) -> ZView:
    app.core.scraper.available = {"threads": True, "heaps": True}
    return app


def test_thread_list_footer_truncates_at_max_with_ellipsis(controller, theme):
    """6 view bindings -> ``Help: ?`` prepended, top 3 shown, trailing overflow indicator."""
    view = ThreadListView(controller, theme)
    hint = view._footer_hint().rstrip()
    parts = [p.strip() for p in hint.split("|")]
    assert parts[0] == "Help: ?"
    assert parts[1:3] == ["Detail: <Enter>", "Kernel objects: k"]
    assert parts[-1] == "…"


def test_a_sorted_header_at_the_screen_edge_keeps_its_mark():
    """The last column ends at the edge, so its sort mark would be cut off."""
    stdscr = MagicMock()

    BaseStateView._draw_header(stdscr, 70, "Watermark Bytes ▲", 15, 85)

    stdscr.addstr.assert_called_once_with(1, 68, "Watermark Bytes ▲")


def test_thread_detail_footer_minimal(controller, theme):
    view = ThreadDetailView(controller, theme)
    assert view._footer_hint() == "Help: ? | Back: <Esc> | Window: +/- "


def test_esc_returns_from_the_thread_detail_as_from_the_object_details(controller, theme):
    view = ThreadDetailView(controller, theme)
    assert view.handle_input(SpecialCode.ESCAPE) == ZViewState.THREAD_LIST_VIEW


def test_heap_detail_footer_matches_the_other_object_views(controller, theme):
    view = HeapDetailView(controller, theme)
    assert view._footer_hint() == "Help: ? | Back: <Esc> | Objects: k "


def test_fatal_error_footer_is_help_gateway_only(controller, theme):
    """A view with zero bindings still advertises the help gateway."""
    view = FatalErrorView(controller, theme)
    assert view._footer_hint() == "Help: ? "


def test_fit_str_pads_when_shorter():
    from zview.frontend.tui.widgets import _fit_str

    assert _fit_str("ab", 6) == "  ab  "
    assert _fit_str("ab", 6, align="<") == "ab    "
    assert _fit_str("ab", 6, align=">") == "    ab"


def test_fit_str_truncates_when_longer():
    """Hard-clip the formatted string at exactly ``width``; never spill over."""
    from zview.frontend.tui.widgets import _fit_str

    assert _fit_str("1234567890", 4) == "1234"
    assert len(_fit_str("9999999 / 99999999", 8)) == 8


def test_truncate_str_returns_unchanged_when_shorter():
    from zview.frontend.tui.widgets import _truncate_str

    assert _truncate_str("hi", 5) == "hi"


def test_truncate_str_returns_unchanged_when_exact():
    """Off-by-one guard: name length equal to column width must NOT be truncated."""
    from zview.frontend.tui.widgets import _truncate_str

    assert _truncate_str("hello", 5) == "hello"


def test_truncate_str_clips_with_ellipsis_when_longer():
    from zview.frontend.tui.widgets import _truncate_str

    assert _truncate_str("hello world", 8) == "hello..."
    assert len(_truncate_str("a_very_long_name_here", 10)) == 10


class _Named:
    """Tiny stand-in for ThreadInfo/HeapInfo with just a ``name``."""

    def __init__(self, name: str):
        self.name = name


_THREAD_SCHEMA = [25, 7, 7, 27, 14]  # floor sum + 4 seps = 84


def test_compute_flex_widths_returns_floor_when_terminal_at_floor():
    from zview.frontend.tui.views.base import compute_flex_widths

    # floor=84, reserved col bumps that to 85 before any growth happens
    assert compute_flex_widths(_THREAD_SCHEMA, 84, []) == _THREAD_SCHEMA
    assert compute_flex_widths(_THREAD_SCHEMA, 85, []) == _THREAD_SCHEMA


def test_compute_flex_widths_distributes_extra_to_bar_when_no_name_overflow():
    """No name needs more than the floor -> all extra to bar."""
    from zview.frontend.tui.views.base import compute_flex_widths

    items = [_Named("main"), _Named("idle")]  # both well under 25
    widths = compute_flex_widths(_THREAD_SCHEMA, 100, items)
    assert widths == [25, 7, 7, 27 + (100 - 84 - 1), 14]


def test_compute_flex_widths_grows_name_only_as_needed():
    """Long name absorbs the extra it needs; remainder goes to bar."""
    from zview.frontend.tui.views.base import compute_flex_widths

    items = [_Named("x" * 36)]
    # extra (after reserve) = 95 - 84 - 1 = 10; name needs 11; takes all 10, bar floor.
    widths = compute_flex_widths(_THREAD_SCHEMA, 95, items)
    assert widths == [35, 7, 7, 27, 14]


def test_compute_flex_widths_caps_name_at_actual_need():
    """Once name is satisfied, leftover goes to bar; name never exceeds longest item."""
    from zview.frontend.tui.views.base import compute_flex_widths

    items = [_Named("x" * 36)]
    # extra = 130 - 84 - 1 = 45; name takes 11 (36 - 25), bar takes the remaining 34
    widths = compute_flex_widths(_THREAD_SCHEMA, 130, items)
    assert widths == [36, 7, 7, 27 + 34, 14]


def test_compute_flex_widths_never_shrinks_below_floor():
    """Bar must never drop below schema floor regardless of input."""
    from zview.frontend.tui.views.base import compute_flex_widths

    # Empty items, terminal == floor: no growth, no shrink.
    widths = compute_flex_widths(_THREAD_SCHEMA, 84, [])
    assert widths[3] >= _THREAD_SCHEMA[3]
    # Long name, tight terminal: name swallows everything; bar must stay at floor.
    widths = compute_flex_widths(_THREAD_SCHEMA, 90, [_Named("x" * 50)])
    assert widths[3] >= _THREAD_SCHEMA[3]


def test_compute_flex_widths_empty_items_is_safe():
    """No data -> max_name defaults to 0; all extra to bar."""
    from zview.frontend.tui.views.base import compute_flex_widths

    widths = compute_flex_widths(_THREAD_SCHEMA, 100, [])
    assert widths[0] == _THREAD_SCHEMA[0]
    assert widths[3] > _THREAD_SCHEMA[3]


# --- handle_input state machines -------------------------------------------------


import curses  # noqa: E402

from zview.backend.base import Location, ThreadInfo  # noqa: E402
from zview.frames import Frame, FrameHistory  # noqa: E402
from zview.frontend.tui.views.base import SpecialCode, ZViewState  # noqa: E402


def _frames(**groups) -> FrameHistory:
    frames = FrameHistory()
    frames.add(Frame(groups))
    return frames


def _make_thread(name: str, addr: int = 0x1000) -> ThreadInfo:
    return ThreadInfo(
        location=Location(addr), stack_start=0, stack_size=1024, name=name, runtime=None
    )


def test_thread_list_handle_input_arrow_keys_move_cursor(controller, theme):
    view = ThreadListView(controller, theme)
    view.cursor = 5
    view.handle_input(curses.KEY_DOWN)
    assert view.cursor == 6
    view.handle_input(curses.KEY_UP)
    assert view.cursor == 5


def test_thread_list_handle_input_sort_cycles_index(controller, theme):
    view = ThreadListView(controller, theme)
    initial = view._current_sort_idx
    view.handle_input(SpecialCode.SORT)
    assert view._current_sort_idx == (initial + 1) % len(view._sort_keys)


def test_thread_list_handle_input_invert_flips_order(controller, theme):
    view = ThreadListView(controller, theme)
    initial = view._is_sort_inverted
    view.handle_input(SpecialCode.INVERSE)
    assert view._is_sort_inverted != initial


def test_thread_list_handle_input_enter_with_no_threads_stays_put(controller, theme):
    """ENTER on an empty list must not crash or transition."""
    controller.core.frames = _frames(threads=[])
    view = ThreadListView(controller, theme)
    assert view.handle_input(SpecialCode.NEWLINE) is None


def test_thread_list_handle_input_enter_selects_and_transitions(controller, theme):
    controller.core.frames = _frames(threads=[_make_thread("main"), _make_thread("idle")])
    view = ThreadListView(controller, theme)
    view.cursor = 1
    state = view.handle_input(SpecialCode.NEWLINE)
    assert state is ZViewState.THREAD_DETAIL_VIEW
    assert controller.detailing_thread in {"main", "idle"}


def test_thread_list_handle_input_quit_sets_running_false(controller, theme):
    controller.is_running = True
    view = ThreadListView(controller, theme)
    view.handle_input(SpecialCode.QUIT)
    assert controller.is_running is False


def test_thread_detail_handle_input_enter_returns_to_list(controller, theme):
    view = ThreadDetailView(controller, theme)
    assert view.handle_input(SpecialCode.NEWLINE) is ZViewState.THREAD_LIST_VIEW


def test_thread_detail_handle_input_quit(controller, theme):
    controller.is_running = True
    view = ThreadDetailView(controller, theme)
    view.handle_input(SpecialCode.QUIT)
    assert controller.is_running is False


def test_heap_detail_handle_input_enter_returns_to_the_objects_list(controller, theme):
    view = HeapDetailView(controller, theme)
    assert view.handle_input(SpecialCode.NEWLINE) is ZViewState.KERNEL_OBJECT_LIST_VIEW


def test_heap_detail_handle_input_quit(controller, theme):
    controller.is_running = True
    view = HeapDetailView(controller, theme)
    view.handle_input(SpecialCode.QUIT)
    assert controller.is_running is False


def test_fatal_error_handle_input_quit(controller, theme):
    controller.is_running = True
    view = FatalErrorView(controller, theme)
    view.handle_input(SpecialCode.QUIT)
    assert controller.is_running is False


def test_footer_hint_uses_label_for_compactness():
    """``label`` populates the footer; ``help_text`` does not leak into it."""

    class _StubView(BaseStateView):
        def keybindings(self):
            return [Keybind("x", "Short", "An overly verbose description")]

        def render(self, *_a, **_kw):
            pass

        def handle_input(self, *_a, **_kw):
            return None

    view = _StubView(MagicMock(), ZViewTUIAttributes.create_mono())
    hint = view._footer_hint()
    assert "Short: x" in hint
    assert "verbose" not in hint


class _StubWin:
    """curses window stand-in; the graph widgets toggle attributes as they draw."""

    def __init__(self, height: int = 24, width: int = 209):
        self._h, self._w = height, width

    def getmaxyx(self):
        return self._h, self._w

    def addstr(self, y, x, text, attr=0):
        assert 0 <= y < self._h, f"row {y} outside height {self._h}"
        assert 0 <= x < self._w, f"col {x} outside width {self._w}"

    def erase(self): ...
    def refresh(self): ...
    def move(self, y, x): ...
    def clrtoeol(self): ...
    def hline(self, y, x, ch, n): ...
    def attron(self, attr): ...
    def attroff(self, attr): ...
    def chgat(self, y, x, n, attr): ...

    def getbkgd(self):
        return 0


def test_thread_detail_history_never_exceeds_the_graph_columns(controller, theme):
    """A surplus of samples would be averaged into moving buckets by the graph."""
    from zview.backend.base import ThreadInfo, ThreadRuntime

    runtime = ThreadRuntime(
        cpu=10.0,
        cpu_normalized=5.0,
        is_active=True,
        stack_watermark=64,
        stack_watermark_percent=25.0,
    )
    thread = ThreadInfo(
        location=Location(0x1000),
        stack_start=0x2000,
        stack_size=512,
        name="worker",
        runtime=runtime,
    )
    controller.core.frames = FrameHistory()
    for _ in range(80):
        controller.core.frames.add(Frame({"threads": [thread]}))
    controller.detailing_thread = "worker"
    controller.min_dimensions = (14, 85)

    view = ThreadDetailView(controller, theme)

    # One sample per frame, however often the view redraws.
    for _ in range(3):
        view.render(_StubWin(width=120), 24, 120)
    assert len(view._usages["cpu"]) == (120 // 2) - 2

    # Shrinking the terminal must bring the history inside the new budget at
    # once, not one sample per frame.
    view.render(_StubWin(width=60), 24, 60)
    assert len(view._usages["cpu"]) == (60 // 2) - 2


def test_thread_detail_graphs_take_one_sample_per_frame(controller, theme):
    """A sample per redraw ran the graphs ten times faster than the poll."""
    from zview.backend.base import ThreadInfo, ThreadRuntime

    runtime = ThreadRuntime(10.0, 5.0, True, 64, 25.0)
    thread = ThreadInfo(Location(0x1000), 0x2000, 512, "worker", runtime)
    controller.core.frames = _frames(threads=[thread])
    controller.detailing_thread = "worker"
    controller.min_dimensions = (14, 85)
    view = ThreadDetailView(controller, theme)

    for _ in range(5):
        view.render(_StubWin(width=120), 24, 120)

    assert view._usages == {"cpu": [5], "load": [10]}


class _TextWin(_StubWin):
    """``_StubWin`` that keeps every string drawn."""

    def __init__(self, height: int = 24, width: int = 209):
        super().__init__(height, width)
        self.drawn: list[str] = []

    def addstr(self, y, x, text, attr=0):
        super().addstr(y, x, text, attr)
        self.drawn.append(text)


def _unmeasured_thread() -> ThreadInfo:
    """A thread on a build without runtime stats or stack fill."""
    from zview.backend.base import ThreadRuntime

    runtime = ThreadRuntime(
        cpu=None,
        cpu_normalized=None,
        is_active=False,
        stack_watermark=None,
        stack_watermark_percent=None,
    )
    return ThreadInfo(
        location=Location(0x1000),
        stack_start=0x2000,
        stack_size=512,
        name="worker",
        runtime=runtime,
    )


def test_an_unmeasured_thread_row_draws_dashes(controller, theme):
    """The row and the all-threads sum show no number the build did not measure."""
    controller.core.frames = _frames(threads=[_unmeasured_thread(), _make_thread("idle")])
    controller.min_dimensions = (14, 85)
    win = _TextWin()

    ThreadListView(controller, theme).render(win, 24, 209)

    assert not [text for text in win.drawn if "None" in text]
    assert sum("- / 512" in text for text in win.drawn) == 1


def test_a_build_without_stack_info_draws_no_stack_size(controller, theme):
    from dataclasses import replace

    unsized = replace(_unmeasured_thread(), stack_start=None, stack_size=None)
    controller.core.frames = _frames(threads=[unsized])
    controller.min_dimensions = (14, 85)
    win = _TextWin()

    ThreadListView(controller, theme).render(win, 24, 209)

    assert not [text for text in win.drawn if "None" in text]
    assert sum("- / -" in text for text in win.drawn) == 2


def test_the_bottom_bar_names_the_patterns_and_the_rows_muted_in_its_view(controller, theme):
    """A muted semaphore narrows nothing in the thread list."""

    controller.muted = {("threads", "logging"): None, ("semaphores", "gate"): None}
    controller.select(Selection(exclude=((None, "main"),)))
    view = ThreadListView(controller, theme)

    assert view._bar_count("Threads: 1-2 of 2", 80) == (
        " Threads: 1-2 of 2 | Patterns: *, !main | 1 muted "
    )
    assert view._bar_count("Threads: 1-2 of 2", 30) == " Threads: 1-2 of 2 | Pattern… "
    controller.muted = {}
    controller.select(Selection())
    assert view._bar_count("Threads: 1-2 of 2", 80) == " Threads: 1-2 of 2 "

    controller.core.scraper.available = {"threads": True, "semaphores": True}
    controller.select(Selection(groups=frozenset()))
    assert view._bar_count("Threads: 0-0 of 0", 80) == " Threads: 0-0 of 0 | Off: threads "


def test_the_bottom_bar_names_the_polls_the_cpu_shares_are_summed_over(controller, theme):
    """One poll alone is the default, and says nothing."""
    from zview.selection import Selection

    controller.select(Selection())
    controller.core.scraper.available = {}
    controller.core.scraper.parts = {"usage_snapshot"}
    threads = controller.core.scraper.groups["threads"]
    threads.usage_window = 1
    view = ThreadListView(controller, theme)
    assert view._bar_count("Threads: 1-2 of 2", 80) == " Threads: 1-2 of 2 "

    threads.usage_window = 4
    assert view._bar_count("Threads: 1-2 of 2", 80) == " Threads: 1-2 of 2 | CPU over 4 polls "


def test_the_all_threads_row_sums_only_the_threads_read(controller, theme):
    """A muted thread's last load would add a stale number to the total."""
    from zview.backend.base import ThreadRuntime

    def thread(name: str, address: int, load: float) -> ThreadInfo:
        runtime = ThreadRuntime(
            cpu=load,
            cpu_normalized=1.0,
            is_active=True,
            stack_watermark=64,
            stack_watermark_percent=25.0,
        )
        return ThreadInfo(Location(address), 0x2000, 512, name, runtime)

    controller.core.frames = _frames(
        threads=[thread("main", 0x1000, 30.0), thread("worker", 0x2000, 70.0)]
    )
    controller.toggle_mute("threads", "worker")
    controller.min_dimensions = (14, 85)
    win = _TextWin()

    ThreadListView(controller, theme).render(win, 24, 209)

    assert sum("30.0%" in text for text in win.drawn) == 2
    assert not [text for text in win.drawn if "100.0%" in text]


def test_unmeasured_values_sort_with_the_unpolled_threads(controller, theme):
    view = ThreadListView(controller, theme)

    for key in view._sort_keys[1:]:
        assert key(_unmeasured_thread()) == key(_make_thread("idle")) == -1


def test_the_detail_view_keeps_no_history_without_runtime_stats(controller, theme):
    """Plotting a 0 would draw the thread idle."""
    controller.core.frames = _frames(threads=[_unmeasured_thread()])
    controller.detailing_thread = "worker"
    controller.min_dimensions = (14, 85)
    view = ThreadDetailView(controller, theme)

    view.render(_StubWin(width=120), 24, 120)

    assert view._usages == {"cpu": [], "load": []}
