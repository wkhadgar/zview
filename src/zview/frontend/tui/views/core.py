# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

import bisect
import curses
import itertools
import os
import textwrap
from collections.abc import Sequence
from typing import NamedTuple

from zview.backend.base import Location, ProbeUnsupported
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
    ExceptionFrame,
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
SHOW_KEYS = Keybind("<Enter>", "Registers", "Show the selected call's registers")
FOCUS_KEYS = Keybind("<Tab>", "Focus", "Switch the arrow keys between the backtrace and registers")

SOURCE_LABELS = ("Function", "Offset", "Address", "Line")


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
    """
    A register: its name, its value, and a dim note on it, empty for none.
    ``is_read`` is false for a value carried from the call below.
    """

    name: str
    value: str
    note: str = ""
    is_read: bool = True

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


def _register_note(name: str, value: int, holder: Location | None, threads: Sequence) -> str:
    """Return the note on a register: the xPSR's words, or where the value falls."""
    if name == "pc":
        return ""
    if name == "xpsr":
        return xpsr_text(value)
    return register_place(value, holder, threads) or ""


def _register_mark(call: Call, name: str) -> str:
    """Return ``~`` for a carried register, and a space beside one in a call that has any."""
    marks = (
        (name not in call.read, "~"),
        (call.read >= call.registers.keys(), ""),
        (True, " "),
    )
    return next(mark for is_case, mark in marks if is_case)


def _frame_call(frame: ExceptionFrame) -> Call:
    """The code an exception frame interrupted, as a call that holds the stacked registers."""
    registers = {
        "r0": frame.r0,
        "r1": frame.r1,
        "r2": frame.r2,
        "r3": frame.r3,
        "r12": frame.r12,
        "lr": frame.lr.address,
        "pc": frame.pc.address,
        "xpsr": frame.xpsr,
    }
    return Call(frame.pc, True, registers, frozenset(registers), frame.holders)


def _scroll_starts(registers: list[list[RegisterCell]], visible: int) -> list[int]:
    """Return the index of the first register on each row that can top the box."""
    starts = list(itertools.accumulate(map(len, registers), initial=0))
    return starts[: max(1, len(registers) - visible + 1)]


def _registers_footer(first: int, last: int, total: int, is_carried_shown: bool) -> str:
    """
    Return the registers box's footer. ``first`` and ``last`` count the shown
    registers from 1, and ``is_carried_shown`` says if a carried one shows.
    """
    parts = (
        ((first, last) != (1, total), f"Registers: {first}-{last} of {total}"),
        (is_carried_shown, "'~' carried, may be stale"),
    )
    return " | ".join(text for applies, text in parts if applies)


def _source_hint(calls: Sequence[Call], index: int) -> str:
    """Return the Source box's first line for the call at ``index``."""
    hints = (
        (index == 0, "The core halted here."),
        (calls[index].is_exception_entry, "The core stacked this pc when the exception began."),
        (True, "This is a return address, so its line is the call to the function above."),
    )
    return next(text for applies, text in hints if applies)


def _entry_index(stop: CoreStop | None) -> int:
    """The index of the call an exception interrupted, else 0 for the innermost call."""
    calls = stop.backtrace.calls if stop is not None and stop.backtrace is not None else ()
    return next((i for i, call in enumerate(calls) if call.is_exception_entry), 0)


def _column_widths(grid: list[list[RegisterCell]]) -> tuple[list[int], list[int]]:
    """Return each grid column's widest name, and its widest whole cell."""
    columns = range(max(map(len, grid)))
    name_ws = [max(len(row[col].name) for row in grid if col < len(row)) for col in columns]
    cell_ws = [
        name_ws[col] + 1 + max(row[col].width for row in grid if col < len(row)) for col in columns
    ]
    return name_ws, cell_ws


class CoreView(BaseStateView):
    """Show why and where the core stopped, its backtrace and its stacked registers."""

    _MIN_BOX_HEIGHT = 3

    def __init__(self, controller: Any, theme: ZViewTUIAttributes):
        super().__init__(controller, theme)
        self._note_attr = theme.PROGRESS_BAR_MEDIUM
        self._cursor_attr = theme.CURSOR
        self._bright_attr = curses.A_NORMAL
        self._dim_attr = theme.INACTIVE | curses.A_DIM
        self._fact_attr = theme.GRAPH_B
        self._calls_box = TUIBox("Backtrace", "innermost first", theme.GRAPH_B)
        self._source_box = TUIBox("Source", "", theme.GRAPH_B)
        self._box_attr = theme.GRAPH_B
        # Esc goes back to this view.
        self._back = ZViewState.THREAD_LIST_VIEW
        # The cursor starts at the top for each new stop.
        self._cursor_stop: CoreStop | None = None
        # The backtrace row at the top of the box.
        self.top_line = 0
        # The call whose registers the box shows.
        self.shown_call = 0
        # The register the box scrolls to, kept when a resize moves it to another row.
        self.register_first = 0
        self.register_top = 0
        self._register_starts = [0]
        # Tab gives the arrows to the registers box.
        self.is_registers_focused = False
        # The registers box has the focus and is on screen.
        self._is_registers_active = False

    def can_open(self) -> bool:
        return self.controller.core.is_live

    def opened(self) -> None:
        if self.controller.state is not ZViewState.CORE_VIEW:
            self._back = self.controller.state

    def keybindings(self) -> list[Keybind]:
        return [
            RESUME_KEYS if self.controller.core.is_halted else HALT_KEYS,
            SHOW_KEYS,
            FOCUS_KEYS,
            BACK_KEYS,
        ]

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
            self._cursor_stop, self.top_line, self.register_first = stop, 0, 0
            self.cursor = self.shown_call = _entry_index(stop)

        is_fault = stop is None or stop.reason is not None
        attr = self._error_attr if is_fault else self._fact_attr
        top = self._draw_facts(stdscr, self._facts(stop, state), 1, width, attr)
        notes = stop_notes(stop) if stop is not None else ()
        for text in (line for note in notes for line in textwrap.wrap(note, max(1, width - 4))):
            stdscr.addstr(top, 2, text, self._note_attr)
            top += 1

        if stop is not None:
            calls = stop.backtrace.calls if stop.backtrace is not None else ()
            threads = self.controller.frames.latest("threads")
            held = calls or ((_frame_call(stop.frame),) if stop.frame is not None else ())
            call = held[min(self.shown_call, len(held) - 1)] if held else None
            read, carried = self._register_grid(call, threads, width) if call else ([], [])
            rows = self._call_rows(calls)
            base = os.path.dirname(self.controller.core.build.elf_path)
            free = height - 2 - top
            registers = read + carried
            visible = max(2, free // 5)
            self._register_starts = _scroll_starts(registers, visible)
            self.register_top = bisect.bisect_right(self._register_starts, self.register_first) - 1
            window = registers[self.register_top : self.register_top + visible]
            first = self._register_starts[self.register_top] + 1
            legend = _registers_footer(
                first,
                first + sum(map(len, window)) - 1,
                sum(map(len, registers)),
                any(not cell.is_read for row in window for cell in row),
            )
            registers_height = 2 + visible
            is_registers_shown = free - registers_height >= self._MIN_BOX_HEIGHT
            self._is_registers_active = self.is_registers_focused and is_registers_shown
            if is_registers_shown:
                free -= registers_height
            is_calls_focused = not self._is_registers_active
            self._draw_calls(stdscr, calls, rows, base, top, free, width, is_calls_focused)
            if is_registers_shown:
                self._draw_registers(
                    stdscr,
                    call,
                    registers,
                    legend,
                    self._is_registers_active,
                    top + free,
                    registers_height,
                    width,
                )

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
        base: str,
        y: int,
        height: int,
        width: int,
        is_focused: bool,
    ) -> None:
        calls_w = width // 2
        self._source_box.draw(stdscr, y, calls_w, height, width - calls_w)
        if not calls:
            self._calls_box.draw(stdscr, y, 0, height, calls_w, is_focused=is_focused)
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
        scroll = (self.top_line, visible, len(rows))
        self._calls_box.draw(stdscr, y, 0, height, calls_w, scroll=scroll, is_focused=is_focused)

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

        room = width - calls_w - 4
        self._draw_source(stdscr, calls, base, y + 1, calls_w + 2, room, height - 2)

    def _draw_source(
        self,
        stdscr: curses.window,
        calls: tuple[Call, ...],
        base: str,
        y: int,
        x: int,
        room: int,
        rows: int,
    ) -> None:
        location = calls[self.cursor].location
        hint = _source_hint(calls, self.cursor)
        path, line = location.site if location.site is not None else ("-", "-")
        label_w = 10
        value_room = max(1, room - label_w)
        values = (
            location.symbol or "-",
            f"{location.offset:#x}",
            f"0x{location.address:08x}",
            str(line),
        )
        fields = tuple(zip(SOURCE_LABELS, values, strict=True))
        hint_lines = textwrap.wrap(hint, max(1, room))[:rows]
        for i, text in enumerate(hint_lines):
            stdscr.addstr(y + i, x, text, self._note_attr)
        top = y + len(hint_lines) + 1
        rows -= len(hint_lines) + 1
        if rows <= 0:
            return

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

    @staticmethod
    def _register_grid(
        call: Call, threads: Sequence, width: int
    ) -> tuple[list[list[RegisterCell]], list[list[RegisterCell]]]:
        """
        Return the rows of the call's read registers, and the rows of its
        carried ones. A row holds as many cells as ``width`` gives every name,
        value and whole note: eight, six, four or two. Notes are cut to the
        room left. A carried value starts with ``~``.
        """
        cells = [
            RegisterCell(
                name,
                _register_mark(call, name)
                + (place(call.location) if name == "pc" else f"0x{value:08x}"),
                _register_note(name, value, call.holders.get(name), threads),
                name in call.read,
            )
            for name, value in call.registers.items()
        ]
        name_w = max((len(cell.name) for cell in cells), default=0)
        columns = next(
            (
                count
                for count in range(8, 2, -2)
                if all(cell.width + 1 + name_w < (width - 4) // count for cell in cells)
            ),
            2,
        )
        read = [cell for cell in cells if cell.is_read]
        carried = [cell for cell in cells if not cell.is_read]
        return (
            [read[i : i + columns] for i in range(0, len(read), columns)],
            [carried[i : i + columns] for i in range(0, len(carried), columns)],
        )

    def _draw_registers(
        self,
        stdscr: curses.window,
        call: Call | None,
        registers: list[list[RegisterCell]],
        legend: str,
        is_focused: bool,
        y: int,
        height: int,
        width: int,
    ) -> None:
        title = "Registers" if call is None else f"Registers of {place(call.location)}"
        scroll = (self.register_top, height - 2, len(registers))
        box = TUIBox(title, legend, self._box_attr)
        box.draw(stdscr, y, 0, height, width, scroll=scroll, is_focused=is_focused)
        if not registers:
            stdscr.addstr(
                y + 1, 2, "ZView could not read the registers."[: width - 4], self._dim_attr
            )
            return

        grid = registers[self.register_top : self.register_top + height - 2]
        columns = max(map(len, registers))
        share = (width - 4) // columns
        name_ws, cell_ws = _column_widths(registers)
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
                value_attr = curses.A_BOLD if cell.is_read else self._dim_attr
                stdscr.addstr(y + 1 + r, x, cell.value[: max(0, width - 2 - x)], value_attr)
                note = cell.shown_note(end - x - len(cell.value) - 1)
                if note:
                    stdscr.addstr(y + 1 + r, x + len(cell.value) + 1, note, self._dim_attr)

    def handle_input(self, key: int) -> ZViewState | None:
        match key:
            case curses.KEY_DOWN if self._is_registers_active:
                row = min(self.register_top + 1, len(self._register_starts) - 1)
                self.register_first = self._register_starts[row]
            case curses.KEY_UP if self._is_registers_active:
                self.register_first = self._register_starts[max(0, self.register_top - 1)]
            case curses.KEY_DOWN:
                stop = self._stop()
                calls = stop.backtrace.calls if stop is not None and stop.backtrace else ()
                self.cursor = max(0, min(self.cursor + 1, len(calls) - 1))
            case curses.KEY_UP:
                self.cursor = max(0, self.cursor - 1)
            case SpecialCode.TAB:
                self.is_registers_focused = not self.is_registers_focused
            case curses.KEY_ENTER | SpecialCode.NEWLINE | SpecialCode.RETURN:
                self.shown_call, self.register_first = self.cursor, 0
            case SpecialCode.HALT:
                self._toggle_halt()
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
