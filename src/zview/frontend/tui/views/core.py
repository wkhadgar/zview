# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

import curses
import os
import textwrap
from typing import NamedTuple

from zview.backend.base import ProbeUnsupported
from zview.frontend.tui.views.base import (
    BACK_KEYS,
    Any,
    BaseStateView,
    Keybind,
    SpecialCode,
    ZViewState,
    ZViewTUIAttributes,
)
from zview.frontend.tui.widgets import TUIBox, _fit_str
from zview.kernel.fault import (
    CoreStop,
    FaultError,
    file_line,
    place,
    register_place,
    state_text,
    stop_facts,
    stop_notes,
    thread_name,
    xpsr_text,
)
from zview.kernel.unwind import Call

HALT_KEYS = Keybind("h", "Halt", "Halt the core and read its registers and backtrace")
RESUME_KEYS = Keybind("h", "Resume", "Let the core run again")
THREAD_KEYS = Keybind("<Enter>", "Thread", "Open the thread that ran the stopped code")


class CallRow(NamedTuple):
    """One backtrace row. A separator row has no site and no call index."""

    name: str
    site: str
    index: int | None
    attr: int


def _path_tree(path: str, base: str, rows: int) -> list[tuple[int, str, bool]]:
    """
    Return ``path`` as (depth, part, is_file) rows. The depth 0 row is the
    directory ``path`` shares with ``base``, then one row per directory below
    it and the file last. When the rows do not fit, the directories under the
    shared one fold into one ``…/`` row.
    """
    root = os.path.commonpath([path, base]) if os.path.isabs(path) else ""
    parts = os.path.relpath(path, root).split("/") if root else path.split("/")
    shown = [(0, root.rstrip("/") + "/", False)] if root else []
    top = len(shown)
    shown += [(top + depth, f"{part}/", False) for depth, part in enumerate(parts[:-1])]
    shown.append((top + len(parts) - 1, parts[-1], True))
    if len(shown) <= rows:
        return shown
    if rows < 3:
        return [[], [(0, parts[-1], True)], [(0, "…/", False), (1, parts[-1], True)]][rows]
    kept = shown[-(rows - 2) :]
    shift = kept[0][0] - 2
    return [shown[0], (1, "…/", False), *((d - shift, part, f) for d, part, f in kept)]


class RegisterCell(NamedTuple):
    """A stacked register: its name, its value, and a dim note on it, empty for none."""

    name: str
    value: str
    note: str = ""

    @property
    def width(self) -> int:
        """The columns the value and its whole note take."""
        return len(self.value) + (len(self.note) + 3 if self.note else 0)

    def shown_note(self, room: int) -> str:
        """Return the note in parentheses, cut to ``room`` columns, or "" if none fits."""
        note = f"({self.note})"
        cuts = (
            (not self.note or room < 4, ""),
            (len(note) <= room, note),
            (True, f"({self.note[: room - 3]}…)"),
        )
        return next(text for is_case, text in cuts if is_case)


def _column_widths(grid: list[list[RegisterCell]]) -> tuple[list[int], list[int]]:
    """Return each grid column's widest name, and its widest whole cell."""
    columns = range(len(grid[0]))
    name_ws = [max(len(row[col].name) for row in grid) for col in columns]
    cell_ws = [name_ws[col] + 1 + max(row[col].width for row in grid) for col in columns]
    return name_ws, cell_ws


class CoreView(BaseStateView):
    """Show why and where the core stopped, its backtrace and its stacked registers."""

    # The registers box hides when the backtrace box would be shorter than this, borders included.
    _MIN_CALLS_HEIGHT = 9

    def __init__(self, controller: Any, theme: ZViewTUIAttributes):
        super().__init__(controller, theme)
        self._note_attr = theme.PROGRESS_BAR_MEDIUM
        self._cursor_attr = theme.CURSOR
        self._bright_attr = curses.A_NORMAL
        self._dim_attr = theme.INACTIVE | curses.A_DIM
        self._fact_attr = theme.GRAPH_B
        self._calls_box = TUIBox("Backtrace", "innermost first", theme.GRAPH_B)
        self._source_box = TUIBox("Source", "", theme.GRAPH_B)
        self._registers_box = TUIBox("Stacked registers", "", theme.GRAPH_B)
        # Esc goes back to this view.
        self._back = ZViewState.THREAD_LIST_VIEW
        # The cursor starts at the top for each new stop.
        self._cursor_stop: CoreStop | None = None
        # The backtrace row at the top of the box.
        self.top_line = 0

    def can_open(self) -> bool:
        return self.controller.core.is_live

    def opened(self) -> None:
        if self.controller.state is not ZViewState.CORE_VIEW:
            self._back = self.controller.state

    def keybindings(self) -> list[Keybind]:
        bindings = [RESUME_KEYS if self.controller.core.is_halted else HALT_KEYS, BACK_KEYS]
        if self._stopped_thread(self._stop()) is not None:
            bindings.insert(1, THREAD_KEYS)
        return bindings

    def _stop(self) -> CoreStop | None:
        return self.controller.core.last_stop

    def render(self, stdscr: curses.window, height: int, width: int) -> None:
        stdscr.erase()
        stop = self._stop()
        state = self._state(stop)
        hint = self._footer_hint()
        self._render_frame(stdscr, hint, height, width)
        if len(state) + 1 + len(hint) < width:
            stdscr.addstr(height - 1, 0, f" {state}", self._frame_attr | curses.A_BOLD)

        if stop is not self._cursor_stop:
            self._cursor_stop, self.cursor, self.top_line = stop, 0, 0

        is_fault = stop is None or stop.reason is not None
        attr = self._error_attr if is_fault else self._fact_attr
        top = self._draw_facts(stdscr, self._facts(stop, state), 1, width, attr)
        notes = stop_notes(stop) if stop is not None else ()
        for text in (line for note in notes for line in textwrap.wrap(note, max(1, width - 4))):
            stdscr.addstr(top, 2, text, self._note_attr)
            top += 1

        if stop is not None:
            calls = stop.backtrace.calls if stop.backtrace is not None else ()
            grid = self._register_grid(stop, width)
            registers_height = 2 + max(1, len(grid))
            free = height - 2 - top
            is_registers_shown = free - registers_height >= self._MIN_CALLS_HEIGHT
            if is_registers_shown:
                free -= registers_height
            self._draw_calls(stdscr, calls, self._call_rows(calls), top, free, width)
            if is_registers_shown:
                self._draw_registers(stdscr, grid, top + free, registers_height, width)

        self._render_status(stdscr, width, height - 2)
        stdscr.refresh()

    def _state(self, stop: CoreStop | None) -> str:
        """Return a short phrase on what the core does now, for the footer."""
        core = self.controller.core
        states = (
            (
                core.is_halted and stop is not None and stop.reason is not None,
                "Held at the fatal error",
            ),
            (core.is_halted, "Halted by ZView"),
        )
        held = next((text for applies, text in states if applies), None)
        text = held or state_text(core.run_state, core.stuck_handler)
        return text[0].upper() + text[1:]

    def _facts(self, stop: CoreStop | None, state: str) -> list[tuple[str, str]]:
        """Return the stop's facts as (title, value) pairs, or the core's state with no stop."""
        if stop is None:
            return [("Core", state)]
        return stop_facts(stop, self._listed_thread(stop.thread))

    def _draw_facts(
        self, stdscr: curses.window, facts: list[tuple[str, str]], y: int, width: int, attr: int
    ) -> int:
        """
        Draw each fact in its own box, left to right, starting a new row when
        a box does not fit. The last box in a row stretches to the row's end.
        Return the first row below the boxes.
        """
        rows: list[list[tuple[str, str, int]]] = [[]]
        used = 0
        for title, value in facts:
            box_w = min(width, max(len(title), len(value)) + 4)
            if rows[-1] and used + box_w > width:
                rows.append([])
                used = 0
            rows[-1].append((title, value, box_w))
            used += box_w

        for row in rows:
            x = 0
            for i, (title, value, box_w) in enumerate(row):
                if i == len(row) - 1:
                    box_w = width - x
                TUIBox(title, "", attr).draw(stdscr, y, x, 3, box_w)
                stdscr.addstr(y + 1, x + 2, value[: box_w - 4], curses.A_BOLD)
                x += box_w
            y += 3
        return y

    def _stopped_thread(self, stop: CoreStop | None) -> str | None:
        """Return the name of the thread that ran the stopped code, if the thread list has it."""
        return self._listed_thread(stop.thread) if stop is not None else None

    def _listed_thread(self, address: int | None) -> str | None:
        """Return the name of the thread at ``address`` if the thread list has it, else ``None``."""
        return thread_name(self.controller.frames.latest("threads"), address)

    def _call_rows(self, calls: tuple[Call, ...]) -> list[CallRow]:
        """
        Return the backtrace rows. When the walk crossed an exception entry,
        the handler's calls above it are dim and the interrupted code below it
        is bright.
        """
        is_crossed = any(call.is_exception_entry for call in calls)
        attr = self._dim_attr if is_crossed else self._bright_attr
        rows = []
        for i, call in enumerate(calls):
            if call.is_exception_entry:
                rows.append(CallRow("--- exception entry ---", "", None, self._error_attr))
                attr = self._bright_attr
            location = call.location
            name = location.symbol or f"0x{location.address:08x}"
            rows.append(CallRow(name, file_line(location) or "-", i, attr))
        return rows

    def _draw_calls(
        self,
        stdscr: curses.window,
        calls: tuple[Call, ...],
        rows: list[CallRow],
        y: int,
        height: int,
        width: int,
    ) -> None:
        calls_w = width // 2
        self._calls_box.draw(stdscr, y, 0, height, calls_w)
        self._source_box.draw(stdscr, y, calls_w, height, width - calls_w)
        if not calls:
            stdscr.addstr(y + 1, 2, "The backtrace is empty."[: calls_w - 4])
            return
        self.cursor = max(0, min(self.cursor, len(calls) - 1))

        visible = max(1, height - 2)
        cursor_row = next(i for i, row in enumerate(rows) if row.index == self.cursor)
        is_after_separator = cursor_row > 0 and rows[cursor_row - 1].index is None
        first_row = cursor_row - 1 if is_after_separator else cursor_row
        if cursor_row >= self.top_line + visible:
            self.top_line = cursor_row - visible + 1
        elif first_row < self.top_line:
            self.top_line = max(0, first_row)

        room = calls_w - 4
        name_w = max((len(row.name) for row in rows if row.site), default=0)
        site_w = max((len(row.site) for row in rows), default=0)
        shown_w = max(1, min(name_w, room - site_w - 2))
        for i, row in enumerate(rows[self.top_line : self.top_line + visible]):
            name = row.name
            if len(name) > shown_w and row.site:
                name = name[: shown_w - 1] + "…"
            text = f"{name:<{shown_w}}  {row.site}" if row.site else name
            attr = self._cursor_attr if row.index == self.cursor else row.attr
            stdscr.addstr(y + 1 + i, 2, _fit_str(text, room, "<"), attr)

        self._draw_source(stdscr, calls, y + 1, calls_w + 2, width - calls_w - 4, height - 2)

    def _draw_source(
        self, stdscr: curses.window, calls: tuple[Call, ...], y: int, x: int, room: int, rows: int
    ) -> None:
        call = calls[self.cursor]
        location = call.location
        hints = (
            (self.cursor == 0, "The core halted here."),
            (call.is_exception_entry, "The core stacked this pc when the exception began."),
            (True, "This is a return address, so its line is the call to the function above."),
        )
        hint = next(text for applies, text in hints if applies)
        path, line = location.site if location.site is not None else ("-", "-")
        label_w = 10
        value_room = max(1, room - label_w)
        fields = (
            ("Function", location.symbol or "-"),
            ("Offset", f"{location.offset:#x}"),
            ("Address", f"0x{location.address:08x}"),
            ("Line", str(line)),
        )
        hint_lines = textwrap.wrap(hint, max(1, room))[:rows]
        for i, text in enumerate(hint_lines):
            stdscr.addstr(y + i, x, text, self._note_attr)
        top = y + len(hint_lines) + 1
        rows -= len(hint_lines) + 1
        if rows <= 0:
            return

        base = os.path.dirname(self.controller.core.build.elf_path)
        tree_rows = max(0, rows - len(fields))
        tree = _path_tree(path, base, tree_rows) if location.site is not None else []
        for i, (label, _) in enumerate((*fields, ("File", ""))[:rows]):
            stdscr.addstr(top + i, x, label[:room], self._dim_attr)
        if room <= label_w:
            return

        for i, (_, value) in enumerate(fields[:rows]):
            stdscr.addstr(top + i, x + label_w, value[:value_room], curses.A_BOLD)
        top += len(fields)
        if location.site is None and rows > len(fields):
            stdscr.addstr(top, x + label_w, "-", curses.A_BOLD)
        for i, (depth, part, is_file) in enumerate(tree):
            attr = curses.A_BOLD if is_file else self._dim_attr
            if depth == 0:
                text = part if len(part) <= value_room else "…" + part[-(value_room - 1) :]
                stdscr.addstr(top + i, x + label_w, text, attr)
                continue
            indent = min(2 * (depth - 1), max(0, value_room - 2 - len(part)))
            stdscr.addstr(top + i, x + label_w + indent, "└ ", self._dim_attr)
            stdscr.addstr(top + i, x + label_w + indent + 2, part[: value_room - indent - 2], attr)

    def _register_grid(self, stop: CoreStop, width: int) -> list[list[RegisterCell]]:
        """
        Return the stacked registers as rows of four cells if each fits whole
        in its share of ``width``, else as rows of two.
        """
        frame = stop.frame
        if frame is None:
            return []
        threads = self.controller.frames.latest("threads")
        scratch = (
            ("r0", frame.r0),
            ("r1", frame.r1),
            ("r2", frame.r2),
            ("r3", frame.r3),
            ("r12", frame.r12),
        )
        cells = [
            *(
                RegisterCell(
                    name,
                    f"0x{value:08x}",
                    register_place(value, frame.holders.get(name), threads) or "",
                )
                for name, value in scratch
            ),
            RegisterCell("lr", place(frame.lr)),
            RegisterCell("pc", place(frame.pc)),
            RegisterCell("xpsr", f"0x{frame.xpsr:08x}", xpsr_text(frame.xpsr)),
        ]
        wide = [cells[i : i + 4] for i in range(0, len(cells), 4)]
        _, cell_ws = _column_widths(wide)
        if all(cell_w < (width - 4) // 4 for cell_w in cell_ws):
            return wide
        return [cells[i : i + 2] for i in range(0, len(cells), 2)]

    def _draw_registers(
        self,
        stdscr: curses.window,
        grid: list[list[RegisterCell]],
        y: int,
        height: int,
        width: int,
    ) -> None:
        self._registers_box.draw(stdscr, y, 0, height, width)
        if not grid:
            stdscr.addstr(y + 1, 2, "There is no exception frame."[: width - 4], self._dim_attr)
            return

        columns = len(grid[0])
        share = (width - 4) // columns
        name_ws, cell_ws = _column_widths(grid)
        is_even = all(cell_w < share for cell_w in cell_ws)
        starts = [
            2 + col * share + ((share - cell_ws[col]) // 2 if is_even else 0)
            for col in range(columns)
        ]
        for r, row in enumerate(grid):
            for col, cell in enumerate(row):
                x = starts[col]
                stdscr.addstr(y + 1 + r, x, f"{cell.name:>{name_ws[col]}}", self._dim_attr)
                x += name_ws[col] + 1
                end = min(width - 2, 2 + (col + 1) * share - 1)
                stdscr.addstr(y + 1 + r, x, cell.value[: max(0, width - 2 - x)], curses.A_BOLD)
                note = cell.shown_note(end - x - len(cell.value) - 1)
                if note:
                    stdscr.addstr(y + 1 + r, x + len(cell.value) + 1, note, self._dim_attr)

    def handle_input(self, key: int) -> ZViewState | None:
        match key:
            case curses.KEY_DOWN:
                stop = self._stop()
                calls = stop.backtrace.calls if stop is not None and stop.backtrace else ()
                self.cursor = max(0, min(self.cursor + 1, len(calls) - 1))
            case curses.KEY_UP:
                self.cursor = max(0, self.cursor - 1)
            case SpecialCode.HALT:
                self._toggle_halt()
            case curses.KEY_ENTER | SpecialCode.NEWLINE | SpecialCode.RETURN:
                name = self._stopped_thread(self._stop())
                if name is not None:
                    self.controller.detailing_thread = name
                    return ZViewState.THREAD_DETAIL_VIEW
            case SpecialCode.ESCAPE:
                return self._back
        return None

    def _toggle_halt(self) -> None:
        core = self.controller.core
        try:
            if core.is_halted:
                core.resume()
                self.controller.report("The core is running again.")
            else:
                core.halt()
                self.controller.report("The core is halted.")
        except (FaultError, ProbeUnsupported) as e:
            self.controller.report(f"Error: {e}")
