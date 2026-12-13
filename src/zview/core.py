# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""One target or recording, polled for the frontend attached to it."""

import contextlib
import enum
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass

from zview.backend.base import CoreState
from zview.backend.replay import ReplayComplete
from zview.frames import Fatal, Frame, FrameHistory, Notice, ReplayEnd
from zview.kernel.fault import (
    FATAL_EXCEPTIONS,
    CoreStop,
    FaultError,
    FaultStatus,
    fatal_notice,
    state_notice,
    stuck_exception,
    summary,
)
from zview.kernel.group import BrokenFrame
from zview.kernel.symbols import SymbolError
from zview.kernel.threads import USAGE_WINDOW_MAX
from zview.orchestrator import ZScraper
from zview.selection import Selection

logger = logging.getLogger("zview.core")

# The number of faults in a row that ends a poll.
MAX_TOLERATED_ERRORS = 3
# Events kept for a frontend that only reads the core's state.
EVENTS_KEPT = 256


class Status(enum.Enum):
    """What the core's poll is doing."""

    # Not polling: before the first poll, after a stop, or between one-frame polls.
    IDLE = "idle"
    POLLING = "polling"
    # The target never connected, or it was lost.
    LOST = "lost"
    # The recording being replayed ended.
    ENDED = "ended"


@dataclass(frozen=True)
class Build:
    """What the firmware fixes: its ELF, the Kconfig it leaves out, and its wait queue layout."""

    # One notice per capability the Kconfig leaves out.
    missing: tuple[str, ...]
    is_waitq_walkable: bool
    elf_path: str

    @classmethod
    def of(cls, scraper: ZScraper) -> "Build":
        return cls(
            tuple(scraper.absent_features()),
            scraper.waitq_flavor == "simple",
            os.path.abspath(scraper.elf_path),
        )


class Core:
    """The poll of one target or recording, its state, and the events it hands the frontend."""

    def __init__(self, scraper: ZScraper):
        self.scraper = scraper
        self.build = Build.of(scraper)
        self.status = Status.IDLE
        # The text of the poll's latest fault, transient or fatal.
        self.last_fault: str | None = None
        # Each event of the poll, for the frontend to take.
        self.events: queue.Queue = queue.Queue(maxsize=EVENTS_KEPT)
        # What the frontend shows: the session's selection, then what it changes.
        self.selection: Selection = scraper.selection
        self.frames = FrameHistory()
        # The period of the poll ``start`` runs, kept for the next one. The poller
        # is that poll's thread.
        self.period: float | None = None
        self._poller: threading.Thread | None = None
        self._stop = threading.Event()
        # Held while a start or a stop changes the poller.
        self._lifecycle = threading.Lock()
        # Held during each frame's reads, so a refresh never reads at the same time
        # as the poll.
        self._reading = threading.Lock()
        self._faults = 0
        self._frames_read = 0
        # The core's run state at the latest frame, None until one is read.
        self._core_state: CoreState | None = None
        # The exception active at the latest frame, and the fatal one it stays in.
        self._active_exception: int | None = None
        self._stuck_exception: int | None = None
        # True once catch_fatal is called. A reattach sets the breakpoint again.
        self.is_catching_fatal = False
        # What the latest halt or the fatal error catch read. A reattach clears it.
        self.last_stop: CoreStop | None = None

    def select(self, selection: Selection) -> None:
        """Show what ``selection`` reads, and read only that from a live target."""
        self.selection = selection
        if self.scraper.is_live:
            self.scraper.selection = selection

    @property
    def is_live(self) -> bool:
        """A target is read, not a recording."""
        return self.scraper.is_live

    @property
    def groups(self) -> tuple[str, ...]:
        """The groups the latest discovery found rows of."""
        return tuple(key for key, available in self.scraper.available.items() if available)

    def check(self, selection: Selection) -> tuple[str, ...]:
        """
        Return one warning for each pattern of ``selection`` that matches no row
        of the latest discovery. Raises ``ValueError`` when it names a group no
        frame holds.
        """
        self.scraper.check_selection(selection)
        return self.scraper.unmatched(selection)

    @property
    def usage_window(self) -> int:
        """
        The number of polls the CPU and load shares are summed over. It is 1 on
        a recording from before the usage snapshot, whose shares are of each
        poll alone.
        """
        summed = "usage_snapshot" in self.scraper.parts
        return self.scraper.groups["threads"].usage_window if summed else 1

    @usage_window.setter
    def usage_window(self, polls: int) -> None:
        self.scraper.groups["threads"].usage_window = max(1, min(USAGE_WINDOW_MAX, polls))

    def poll(self, period: float | None = None, frames: int | None = None) -> None:
        """
        Read one frame and put it on ``events``. With ``period``, read one
        every ``period`` seconds until ``stop``, ``frames`` frames when given,
        the end of a recording, or ``MAX_TOLERATED_ERRORS`` faults in a row.
        """
        self._faults = 0
        self._frames_read = 0
        try:
            self.scraper.connect()
        except Exception as e:
            self._publish(Fatal(f"Failed to connect to target: {e}"))
            return

        if period is None:
            self._read()
            return

        self.status = Status.POLLING
        while not self._stop.is_set() and (frames is None or self._frames_read < frames):
            started = time.perf_counter()
            if not self.is_halted and not self._read():
                break
            # Sleep only the remainder of the period, so the poll cadence tracks
            # the requested period instead of period-plus-read-time. When the
            # reads already exceed the period, poll back-to-back (no sleep).
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, period - elapsed))
        if self.status is Status.POLLING:
            self.status = Status.IDLE

    @property
    def is_polling(self) -> bool:
        """A poll ``start`` began is still running."""
        return self._poller is not None and self._poller.is_alive()

    def start(self, period: float, frames: int | None = None) -> None:
        """
        Poll with ``period`` on a thread of its own, unless a poll is running.
        A stop called before this call does not affect the new poll. A stop
        called after it ends this poll.
        """
        with self._lifecycle:
            if self.is_polling:
                return
            self._stop.clear()
            self.period = period
            self._poller = threading.Thread(target=self.poll, args=(period, frames), daemon=True)
            self._poller.start()

    def stop(self) -> None:
        """
        End a poll running with a period after its current frame, and wait
        for it: a slow probe takes over a second to read one, and stays open
        until then. The poll's own thread stops it without waiting.
        """
        with self._lifecycle:
            self._stop.set()
            poller = self._poller
        if poller is None or poller is threading.current_thread():
            return
        poller.join()
        with self._lifecycle:
            if self._poller is poller:
                self._poller = None

    def discover(self) -> None:
        """Find the target's rows. A failure is a notice on ``events``."""
        try:
            self.scraper.discover()
        except RuntimeError as e:
            self._publish(Notice(f"Unable to update available threads [{e}]"))

    @property
    def detail_fields(self) -> dict[str, tuple[str, ...]]:
        """The groups found that have a full read, and the fields it fills."""
        groups = self.scraper.groups
        return {key: groups[key].detail_fields for key in self.groups if groups[key].detail_fields}

    def detail(self, group: str, address: int | None) -> None:
        """
        Read the object of ``group`` at ``address`` in full, as a detail view
        shows it. With ``address`` None, no object of ``group`` is read in
        full. ``detail_fields`` names the groups that have a full read.
        """
        with self._reading:
            self.scraper.groups[group].detailed = address

    def read_symbol(self, name: str, max_bytes: int) -> dict:
        """
        Read a global variable once, outside the frame and between its reads,
        decoded from its DWARF type. Raises ``SymbolError`` on a recording,
        which holds no such read, and as ``ZScraper.read_symbol`` does.
        """
        if not self.is_live:
            raise SymbolError("A recording holds only the reads it was made with: no symbols.")
        with self._reading:
            return self.scraper.read_symbol(name, max_bytes)

    def read_fault(self) -> FaultStatus:
        """
        Read the Cortex-M fault status registers once, outside the frame and
        between its reads. Raises ``FaultError`` on a recording, which holds no
        such read, and as ``ZScraper.read_fault`` does.
        """
        if not self.is_live:
            raise FaultError("A recording holds only the reads it was made with: no fault status.")
        with self._reading:
            return self.scraper.read_fault()

    @property
    def is_faulted(self) -> bool:
        """The latest frame found the core stuck in a fatal exception's handler, or locked up."""
        return self._stuck_exception is not None or self.is_locked_up

    @property
    def stuck_handler(self) -> str | None:
        """Return the fatal exception whose handler the core is stuck in, or ``None``."""
        return FATAL_EXCEPTIONS.get(self._stuck_exception)

    @property
    def is_locked_up(self) -> bool:
        """The latest frame found the core locked up."""
        return self._core_state is CoreState.LOCKED_UP

    @property
    def is_halted(self) -> bool:
        """The core is held halted by ``halt``; the poll reads no frame until ``resume``."""
        return self.scraper.is_held

    @property
    def run_state(self) -> str:
        """Return what the core does now: halted, stuck, locked_up or running."""
        states = (
            (self.is_halted, "halted"),
            (self._stuck_exception is not None, "stuck"),
            (self.is_locked_up, "locked_up"),
            (True, "running"),
        )
        return next(state for applies, state in states if applies)

    def halt(self) -> CoreStop:
        """
        Stop the core until ``resume``, between the poll's frames, and read
        what it holds into ``stop``. A core already held keeps its stop.
        Raises ``ProbeUnsupported`` on a recording or a backend that cannot halt.
        """
        if self.is_halted and self.last_stop is not None:
            return self.last_stop
        with self._reading:
            self.scraper.halt()
            registers = self.scraper.read_registers()
            frame = self.scraper.read_exception_frame(registers)
            self.last_stop = self.scraper.read_stop(registers, frame)
        return self.last_stop

    def resume(self) -> None:
        """Let the core run again after a ``halt``, and the poll read frames."""
        with self._reading:
            self.scraper.resume()

    def catch_fatal(self) -> None:
        """
        Stop the core when it enters Zephyr's fatal error path. When that
        happens, ``stop`` is set and the poll pauses until ``resume``. Raises
        ``FaultError`` or ``ProbeUnsupported`` if the breakpoint cannot be set.
        """
        with self._reading:
            self.scraper.catch_fatal()
        self.is_catching_fatal = True

    def refresh(self) -> None:
        """Find the target's rows again, and clear the baselines the next frame seeds."""
        with self._reading:
            self.scraper.discover()
            self.scraper.reset_runtime_state()

    def reattach(self) -> None:
        """
        With the poll stopped, reattach the target and find its rows again.
        The history starts over, since a rebuilt ELF can reassign the
        addresses rows are kept by. The fault of the lost target is cleared
        once it is reattached.
        """
        self.frames = FrameHistory()
        self._core_state = None
        self._active_exception = self._stuck_exception = None
        self.last_stop = None
        self.scraper.reattach()
        if self.is_catching_fatal:
            self.scraper.catch_fatal()
        self.build = Build.of(self.scraper)
        self.refresh()
        self.status, self.last_fault = Status.IDLE, None

    def _read(self) -> bool:
        """Read one frame and hand it out. False once the poll must end."""
        try:
            with self._reading:
                frame = Frame(self.scraper.read_frame())
            self._watch_core()
            self.frames.add(frame)
            self._publish(frame)
            self._frames_read += 1
            self._faults = 0
        except ReplayComplete as e:
            self._publish(ReplayEnd(str(e)))
            return False
        except BrokenFrame as e:
            logger.warning("Broken frame captured (%s); resyncing baselines.", e)
            with self._reading:
                self.scraper.reset_runtime_state()
        except Exception as e:
            self._faults += 1
            if self._faults >= MAX_TOLERATED_ERRORS:
                self._publish(Fatal(f"Target lost after {MAX_TOLERATED_ERRORS} retries: {e}"))
                return False
            # One message per fault, not one per attempt: the message log
            # counts the repeats, which is the retry number.
            self._publish(Notice(f"Transient read fault: {e}"))
        return True

    def _watch_core(self) -> None:
        """
        Publish a notice when the core's run state changes, with the fault on a
        lockup, and when it stays in a fatal exception's handler.
        """
        with self._reading:
            state = self.scraper.core_state()
            active = self.scraper.active_exception()
            fault_line = caught = None
            if state is CoreState.LOCKED_UP and state is not self._core_state:
                with contextlib.suppress(FaultError):
                    fault_line = summary(self.scraper.read_fault())
            is_new_halt = state is CoreState.HALTED and state is not self._core_state
            if is_new_halt and self.is_catching_fatal and not self.is_halted:
                caught = self.scraper.caught_fatal()
        if caught is not None:
            self.last_stop = caught
            self._publish(Notice(fatal_notice(caught)))
        elif (text := state_notice(self._core_state, state, fault_line)) is not None:
            self._publish(Notice(text, is_fault=state is CoreState.LOCKED_UP))
        self._core_state = state

        stuck = stuck_exception(self._active_exception, active)
        if stuck is not None and stuck != self._stuck_exception:
            self._publish(Notice(f"the core is stuck in its {FATAL_EXCEPTIONS[stuck]} handler"))
        self._active_exception, self._stuck_exception = active, stuck

    def _publish(self, item: Frame | Notice | Fatal | ReplayEnd) -> None:
        """
        Update the status and the last fault from ``item``, then put it on
        ``events``. When ``events`` is full, a frame or a notice is dropped,
        and an end of the poll replaces the oldest event.
        """
        match item:
            case Fatal(text):
                self.status, self.last_fault = Status.LOST, text
            case Notice(text, is_fault=True):
                self.last_fault = text
            case ReplayEnd():
                self.status = Status.ENDED
        while True:
            try:
                self.events.put_nowait(item)
                return
            except queue.Full:
                if not isinstance(item, Fatal | ReplayEnd):
                    return
                with contextlib.suppress(queue.Empty):
                    self.events.get_nowait()
