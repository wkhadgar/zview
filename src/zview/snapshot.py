# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Headless recording, replay, and single-frame helpers used by the CLI commands."""

import queue
import sys
import time

from zview.backend.base import AbstractScraper
from zview.backend.image import verify_target_image
from zview.backend.recording import RecordingScraper
from zview.core import Core
from zview.frames import Fatal, Frame, Notice, ReplayEnd
from zview.kernel import fault
from zview.kernel.fault import CoreStop
from zview.kinds import KINDS
from zview.orchestrator import ZScraper
from zview.selection import Selection
from zview.target import Target


def serialize_frame(frame: dict) -> dict:
    """Return the frame's rows as their kinds write them to JSON, and its core when it has one."""
    rows = {
        kind.key: [kind.to_json(info) for info in frame[kind.key]]
        for kind in KINDS
        if kind.key in frame
    }
    if "core" not in frame:
        return rows
    core = frame["core"]
    return rows | {"core": None if core is None else fault.core_to_json(**core)}


def dump_single_frame(
    target: Target,
    period: float = 0.1,
    frame: int = 1,
    timeout: float | None = None,
    selection: Selection | None = None,
    is_halted: bool = False,
) -> dict:
    """
    Return the Nth valid polling frame (1-indexed; default 1), with only the
    rows ``selection`` reads. A live target reads only those rows. A recording
    has the reads it was made with, so its frames are filtered after.
    The frame's ``core`` key holds the core's state, handler, stop and thread name, or
    ``None`` on a recording. With ``is_halted``, it halts the core before the
    Nth frame and resumes it after.
    Raises ``ValueError`` for ``frame < 1``, ``RuntimeError`` on fatal scraper
    error or recording exhaustion, ``TimeoutError`` past ``timeout`` seconds.
    ``timeout`` defaults to ``max(5.0, frame * max(period, 0.1) * 5.0)``.
    """
    if frame < 1:
        raise ValueError("frame must be >= 1")
    selection = selection or Selection()
    if timeout is None:
        timeout = max(5.0, frame * max(period, 0.1) * 5.0)

    with target.open(selection) as core:
        for notice in core.check(selection):
            print(notice, file=sys.stderr)
        deadline = time.monotonic() + timeout
        try:
            if not is_halted:
                core.start(period)
                groups = _wait_frame(core, frame, frame, timeout, deadline)
                return selection.keep(groups) | {"core": _core(core, None, groups)}

            if frame > 1:
                core.start(period, frames=frame - 1)
                _wait_frame(core, frame - 1, frame, timeout, deadline)
                core.stop()
            stop = core.halt()
            try:
                core.poll()
                groups = _wait_frame(core, 1, frame, timeout, deadline)
                return selection.keep(groups) | {"core": _core(core, stop, groups)}
            finally:
                core.resume()
        finally:
            core.stop()


def _wait_frame(core: Core, count: int, frame: int, timeout: float, deadline: float) -> dict:
    """
    Return the groups of the ``count``th frame ``core`` hands out, printing
    its notices on stderr. The errors name ``frame`` and ``timeout``.
    """
    seen = 0
    while time.monotonic() < deadline:
        try:
            item = core.events.get(timeout=0.1)
        except queue.Empty:
            continue
        match item:
            case Fatal(text):
                raise RuntimeError(text)
            case Notice(text):
                print(text, file=sys.stderr)
            case ReplayEnd():
                raise RuntimeError(
                    f"Recording has only {seen} frames; --frame {frame} out of range."
                )
            case Frame(groups):
                seen += 1
                if seen >= count:
                    return groups
    raise TimeoutError(f"No frame {frame} within {timeout} seconds")


def _core(core: Core, stop: CoreStop | None, groups: dict) -> dict | None:
    """
    Return the core's state, its stuck handler, ``stop`` and the name of the
    stop's thread in ``groups``, or ``None`` on a recording.
    """
    if not core.is_live:
        return None
    address = stop.thread if stop is not None else None
    return {
        "state": core.run_state,
        "handler": core.stuck_handler,
        "stop": stop,
        "thread_name": fault.thread_name(groups.get("threads", ()), address),
    }


def record_session(
    backend: AbstractScraper,
    elf_path,
    out_path,
    duration: float | None = None,
    frames: int | None = None,
    period: float = 0.1,
    selection: Selection | None = None,
    source: dict | None = None,
) -> int:
    """
    Record a polling session to ``out_path``. Requires one of ``duration``
    (seconds) or ``frames`` (count). Captures fragmentation maps for every
    heap so replay can navigate to any heap detail without drift. A live
    target reads only the rows ``selection`` reads, and the header says so;
    a replay keeps its recording's. The header has ``source``, which names
    the runner, target and clock the session is read through, and ``period``.
    Returns frame count.
    """
    if duration is None and frames is None:
        raise ValueError("record_session requires either duration or frames bound")

    # The image is checked on the backend itself, not the recorder, so the
    # read stays out of the recording.
    if backend.is_live:
        backend.connect()
        verify_target_image(backend, elf_path)

    recorder = RecordingScraper(backend, out_path)
    # Built before connect: the header is written there, and the constructor
    # only reads the ELF.
    scraper = ZScraper(recorder, elf_path)
    core = Core(scraper)
    selection = selection or Selection()
    scraper.check_selection(selection)
    core.select(selection)
    recorder.declare_features(scraper.active_features())
    recorder.declare_selection(scraper.selection)
    recorder.declare_source({**(source or {}), "period": period})

    with recorder:
        scraper.discover()
        for notice in scraper.unmatched(scraper.selection):
            print(notice, file=sys.stderr)
        scraper.capture_all()

        # The poll stops at the bound itself: it runs a frame ahead of this loop.
        core.start(period, frames)

        captured = 0
        start = time.monotonic()
        try:
            while True:
                try:
                    frame = core.events.get(timeout=0.1)
                except queue.Empty:
                    # A poll bounded in frames that ended has nothing more to hand out.
                    if not core.is_polling and core.events.empty():
                        break
                else:
                    match frame:
                        case Fatal(text):
                            raise RuntimeError(text)
                        case ReplayEnd():
                            break
                        case Frame():
                            captured += 1
                            if frames is not None and captured >= frames:
                                break
                if duration is not None and (time.monotonic() - start) >= duration:
                    break
        finally:
            core.stop()
        return captured
