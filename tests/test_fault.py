# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest

from zview.backend.base import CoreState, Location, ThreadInfo
from zview.kernel.fault import (
    BFARVALID,
    MMARVALID,
    XPSR_THUMB,
    CoreRegisters,
    CoreStop,
    ExceptionFrame,
    FaultError,
    core_lines,
    decode,
    fatal_notice,
    is_thread_known,
    register_place,
    state_notice,
    stop_notes,
    stuck_exception,
    summary,
    xpsr_text,
)
from zview.kernel.unwind import Backtrace, Call
from zview.orchestrator import ZScraper

CODE = range(0x1000, 0x2000)

MPU_DATA = 1 << 1
PRECISE_BUS = 1 << 9
FORCED = 1 << 30


def _words(cfsr: int, hfsr: int = 0, mmfar: int = 0, bfar: int = 0) -> list[int]:
    return [cfsr, hfsr, 0, mmfar, bfar, 0]


def test_an_address_counts_only_when_the_core_marks_it_valid():
    status = decode(_words(MPU_DATA | PRECISE_BUS, mmfar=0x1000, bfar=0x2000))

    assert (status.mmfar, status.bfar) == (None, None)


def test_a_valid_address_of_zero_is_kept():
    assert decode(_words(MPU_DATA | MMARVALID, mmfar=0)).mmfar == Location(0)


def test_the_causes_lead_with_the_fault_before_its_escalation():
    status = decode(_words(PRECISE_BUS, hfsr=FORCED))

    assert status.causes == (
        "precise bus error on a data access",
        "a fault escalated to a hard fault",
    )


def test_a_clean_status_reads_as_no_fault():
    assert summary(decode(_words(0))) == "no fault detected"


def test_the_summary_names_each_valid_address_by_its_kind():
    cfsr = MPU_DATA | MMARVALID | PRECISE_BUS | BFARVALID
    line = summary(decode(_words(cfsr, mmfar=0x1000, bfar=0x20010000)))

    assert "bus at 0x20010000" in line
    assert "data at 0x1000" in line


def test_a_core_without_the_registers_is_refused_before_any_read():
    scraper = object.__new__(ZScraper)
    scraper._elf_inspector = MagicMock(cpu_arch=12)
    scraper._m_scraper = MagicMock()

    with pytest.raises(FaultError, match="no fault status registers"):
        scraper.read_fault()
    scraper._m_scraper.direct.read32.assert_not_called()


@pytest.mark.parametrize(
    ("previous", "state"),
    [
        (None, None),
        (None, CoreState.RUNNING),
        (CoreState.RUNNING, CoreState.RUNNING),
        (CoreState.LOCKED_UP, None),
    ],
)
def test_a_steady_or_unknown_state_says_nothing(previous, state):
    assert state_notice(previous, state, None) is None


def test_a_board_found_halted_says_so():
    assert state_notice(None, CoreState.HALTED, None) == "the core is halted"


def test_a_lockup_carries_its_fault():
    line = state_notice(CoreState.RUNNING, CoreState.LOCKED_UP, "fault detected: divide by zero")

    assert line == "the core locked up: fault detected: divide by zero"


def test_a_lockup_without_fault_registers_is_still_told():
    assert state_notice(CoreState.RUNNING, CoreState.LOCKED_UP, None) == "the core is locked up"


def test_a_core_that_runs_after_a_halt_says_so():
    assert state_notice(CoreState.HALTED, CoreState.RUNNING, None) == "the core runs again"


def _frame(pc: int = 0x1100, lr: int = 0, xpsr: int = XPSR_THUMB) -> ExceptionFrame:
    return ExceptionFrame(0x2000_0000, 0, 0, 0, 0, 0, Location(lr), Location(pc), xpsr)


@pytest.mark.parametrize(
    ("frame", "is_stacked"),
    [
        (_frame(), True),
        (_frame(lr=0xFFFF_FFFD), True),
        (_frame(xpsr=0), False),
        (_frame(pc=0x1101), False),
        (_frame(pc=0x3000), False),
    ],
    ids=["thread entry", "nested exception", "no thumb bit", "odd pc", "pc out of code"],
)
def test_a_frame_counts_only_as_the_core_stacks_one(frame, is_stacked):
    assert frame.is_stacked(lambda at: at in CODE) is is_stacked


def _halted_scraper(words: list[int]) -> ZScraper:
    scraper = object.__new__(ZScraper)
    scraper._elf_inspector = MagicMock()
    scraper._elf_inspector.locate = Location
    scraper._elf_inspector.locate_return = Location
    scraper._elf_inspector.containing_function = lambda at: ("f", 0x1000) if at in CODE else None
    scraper._m_scraper = MagicMock()
    scraper._m_scraper.direct.read32.return_value = words
    scraper._catch_at = None
    return scraper


def _registers(symbol: str) -> CoreRegisters:
    pc = Location(0x1200, symbol)
    return CoreRegisters(0, 0, 0x2000_1000, Location(0), pc, XPSR_THUMB, 0x2000_1000, 0x2000_2000)


def test_a_frame_is_read_at_the_psp_of_a_core_halted_in_the_fatal_path():
    scraper = _halted_scraper([1, 2, 3, 4, 12, 0, 0x1100, XPSR_THUMB])

    frame = scraper.read_exception_frame(_registers("arch_system_halt"))

    scraper._m_scraper.direct.read32.assert_called_once_with(0x2000_2000, 8)
    assert (frame.address, frame.r0, frame.pc) == (0x2000_2000, 1, Location(0x1100))


def test_no_frame_is_read_outside_the_fatal_path():
    scraper = _halted_scraper([])

    assert scraper.read_exception_frame(_registers("idle")) is None
    scraper._m_scraper.direct.read32.assert_not_called()


def test_words_at_the_psp_that_are_no_frame_give_none():
    scraper = _halted_scraper([0] * 8)

    assert scraper.read_exception_frame(_registers("z_fatal_error")) is None


@pytest.mark.parametrize(
    ("previous", "active", "stuck"),
    [
        (6, 6, 6),
        (11, 11, 11),
        (2, 2, 2),
        (0, 6, None),
        (6, 0, None),
        (32, 32, None),
        (None, None, None),
    ],
    ids=["usage fault", "svc", "nmi", "just entered", "left", "long isr", "unread"],
)
def test_the_core_is_stuck_only_in_a_fatal_exception_on_two_polls(previous, active, stuck):
    assert stuck_exception(previous, active) == stuck


def test_a_recording_reads_no_active_exception():
    scraper = object.__new__(ZScraper)
    scraper._elf_inspector = MagicMock(cpu_arch=17)
    scraper._m_scraper = MagicMock(is_live=False)

    assert scraper.active_exception() is None
    scraper._m_scraper.direct.read32.assert_not_called()


def test_a_core_zview_halted_runs_again_before_the_probe_lets_go():
    scraper = object.__new__(ZScraper)
    scraper._m_scraper = MagicMock()
    scraper.is_held = False
    scraper._catch_at = None
    scraper.halt()

    scraper.release()

    scraper._m_scraper.direct.resume.assert_called_once()
    assert not scraper.is_held


def _caught(pc: int) -> ZScraper:
    scraper = _halted_scraper([1, 2, 3, 4, 12, 0, 0x1100, XPSR_THUMB])
    scraper._catch_at = 0x1800
    scraper._elf_inspector.enumerators.return_value = {0x22: "K_ERR_ARM_USAGE_ILLEGAL_EXC_RETURN"}
    registers = CoreRegisters(
        0x22, 0x2000_3000, 0, Location(0), Location(pc), XPSR_THUMB | 3, 0, 0x2000_2000
    )
    scraper.read_registers = lambda: registers
    scraper.backtrace = lambda registers: Backtrace(())
    scraper.is_held = False
    return scraper


def test_a_core_halted_on_the_catch_is_held_with_its_reason_and_frame():
    scraper = _caught(0x1800)

    fatal = scraper.caught_fatal()

    assert (fatal.reason, fatal.reason_name) == (0x22, "K_ERR_ARM_USAGE_ILLEGAL_EXC_RETURN")
    assert fatal.frame.address == 0x2000_3000
    scraper._m_scraper.direct.read32.assert_called_once_with(0x2000_3000, 8)
    scraper._m_scraper.direct.clear_breakpoint.assert_called_once_with(0x1800)
    assert scraper.is_held


def test_a_core_halted_elsewhere_is_no_catch_and_keeps_the_breakpoint():
    scraper = _caught(0x1200)

    assert scraper.caught_fatal() is None
    assert not scraper.is_held
    scraper._m_scraper.direct.clear_breakpoint.assert_not_called()


def test_a_release_clears_the_catch():
    scraper = _caught(0x1200)

    scraper.release()

    scraper._m_scraper.direct.clear_breakpoint.assert_called_once_with(0x1800)


@pytest.mark.parametrize(
    ("name", "pc", "has_frame", "line"),
    [
        (
            "K_ERR_ARM_USAGE_DIV_0",
            Location(0x1A1C, "compute", offset=0x1C),
            True,
            "K_ERR_ARM_USAGE_DIV_0, detected in compute+0x1c",
        ),
        (
            "K_ERR_ARM_USAGE_DIV_0",
            Location(0x1A00, "compute"),
            True,
            "K_ERR_ARM_USAGE_DIV_0, detected in compute",
        ),
        (None, Location(0x2000_1234), True, "reason 0x22, detected in 0x20001234"),
        (
            "K_ERR_ARM_USAGE_ILLEGAL_EXC_RETURN",
            None,
            False,
            "K_ERR_ARM_USAGE_ILLEGAL_EXC_RETURN, with no exception frame",
        ),
    ],
    ids=["offset", "function start", "unnamed outside code", "no frame"],
)
def test_a_fatal_error_reads_as_its_reason_and_where_it_faulted(name, pc, has_frame, line):
    frame = (
        ExceptionFrame(0x2000_3000, 0, 0, 0, 0, 0, Location(0), pc, XPSR_THUMB)
        if has_frame
        else None
    )
    registers = CoreRegisters(0x22, 0, 0, Location(0), Location(0), XPSR_THUMB, 0, 0)

    notice = fatal_notice(CoreStop(registers, frame, None, None, 0x22, name))

    assert notice == f"the core stopped on a fatal error: {line}"


@pytest.mark.parametrize(
    ("exc_return", "ipsr", "has_frame", "is_known"),
    [
        (0xFFFF_FFFD, 3, True, True),
        (0xFFFF_FFFD, 3, False, False),
        (0xFFFF_FFF1, 3, True, False),
        (None, 0, False, True),
        (None, 0x25, False, False),
    ],
    ids=["from a thread", "damaged frame", "from an isr", "halt in a thread", "halt in an isr"],
)
def test_the_stop_names_a_thread_only_when_it_ran_the_code(exc_return, ipsr, has_frame, is_known):
    registers = CoreRegisters(0, 0, 0, Location(0), Location(0), XPSR_THUMB | ipsr, 0, 0)
    frame = (
        ExceptionFrame(0x2000_3000, 0, 0, 0, 0, 0, Location(0), Location(0x1100), XPSR_THUMB)
        if has_frame
        else None
    )

    assert is_thread_known(registers, frame, Backtrace((), exc_return)) is is_known


_FRAME = ExceptionFrame(0x2000_3000, 0, 0, 0, 0, 0, Location(0), Location(0x1100), XPSR_THUMB)


@pytest.mark.parametrize(
    ("ipsr", "has_frame", "backtrace", "thread", "notes"),
    [
        (6, True, Backtrace((), 0xFFFF_FFFD), 0x2000_1000, ()),
        (0, False, Backtrace(()), 0x2000_1000, ("ZView found no exception frame",)),
        (6, False, Backtrace((), 0xFFFF_FFFD), None, ("ZView found", "Without the frame")),
        (6, True, None, None, ("The probe cannot read", "Without a backtrace")),
        (6, True, Backtrace(()), None, ("The walk found no exception entry",)),
        (0x25, True, Backtrace((), 0xFFFF_FFF1), None, ("The fault came from an interrupt",)),
        (6, True, Backtrace((), 0xFFFF_FFFD), None, ("The ELF does not name",)),
    ],
    ids=[
        "nothing lacking",
        "a thread-mode halt without a frame",
        "an overwritten frame",
        "no backtrace",
        "no exception entry",
        "an interrupt",
        "no current thread in the ELF",
    ],
)
def test_each_missing_part_gets_its_reason(ipsr, has_frame, backtrace, thread, notes):
    registers = CoreRegisters(0, 0, 0, Location(0), Location(0), XPSR_THUMB | ipsr, 0, 0)
    stop = CoreStop(registers, _FRAME if has_frame else None, backtrace, thread)

    lines = stop_notes(stop)

    assert len(lines) == len(notes)
    assert all(line.startswith(start) for line, start in zip(lines, notes, strict=True))


@pytest.mark.parametrize(
    ("state", "handler", "line"),
    [
        ("running", None, "core: running"),
        ("stuck", "UsageFault", "core: stuck in its UsageFault handler"),
        ("locked_up", None, "core: locked up"),
        ("halted", None, "core: halted"),
    ],
)
def test_the_core_line_says_what_the_core_does(state, handler, line):
    assert core_lines(state, handler, None) == [line]


def test_the_core_lines_give_a_caught_stop_and_its_calls():
    halted_in = Location(0x1000_0020, "arch_system_halt", ("/z/kernel/fatal.c", 30), 0xE)
    culprit = Location(0x1000_0100, "trap_inner", ("/app/main.c", 56))
    registers = CoreRegisters(0, 0x22, 0, Location(0), halted_in, 6, 0, 0)
    frame = ExceptionFrame(0x2000_0000, 0, 0, 0, 0, 0, Location(0), culprit, XPSR_THUMB)
    backtrace = Backtrace((Call(halted_in), Call(culprit, is_exception_entry=True)), 0xFFFF_FFFD)
    stop = CoreStop(registers, frame, backtrace, 0x2000_0A10, 0x22, "K_ERR_X")

    assert core_lines("halted", None, stop) == [
        "core: halted",
        "stop: K_ERR_X, UsageFault, thread 0x20000a10, detected in trap_inner (main.c:56)",
        "  #0 arch_system_halt+0xe (fatal.c:30)",
        "  --- exception entry ---",
        "  #1 trap_inner (main.c:56)",
    ]


def test_the_core_lines_place_a_halt_on_request_at_its_pc():
    halted_in = Location(0x1000_0300, "k_cpu_idle", None, 4)
    registers = CoreRegisters(0, 0, 0, Location(0), halted_in, 0, 0, 0)
    stop = CoreStop(registers, None, Backtrace(()), None)

    assert core_lines("halted", None, stop)[1] == "stop: halted in k_cpu_idle+0x4"


_THREADS = [
    ThreadInfo(Location(0x2000_1000), 0x2000_2000, 0x400, "main", None),
    ThreadInfo(Location(0x2000_1100), None, None, "slab_id", None),
]


@pytest.mark.parametrize(
    ("value", "holder", "text"),
    [
        (0x2000_2010, Location(0x2000_2010, "z_main_stack", None, 0x10), "in main's stack"),
        (
            0x2000_1118,
            Location(0x2000_1118, "_k_thread_obj_slab_id", None, 0x18),
            "in slab_id's thread",
        ),
        (0x1000_0104, Location(0x1000_0104, "trap_inner", None, 4), "in trap_inner+0x4"),
        (0x1, None, None),
    ],
)
def test_a_register_value_is_placed_by_the_first_thing_that_holds_it(value, holder, text):
    assert register_place(value, holder, _THREADS) == text


@pytest.mark.parametrize(
    ("xpsr", "text"),
    [
        (0x0910_0000, "Thread mode, Q"),
        (0x6100_0006, "UsageFault, Z, C"),
        (0x0100_0021, "IRQ 17"),
    ],
)
def test_a_stacked_xpsr_reads_as_its_exception_and_flags(xpsr, text):
    assert xpsr_text(xpsr) == text
