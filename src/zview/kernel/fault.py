# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""
The Cortex-M fault status registers, where they are and what their bits say,
and the core registers and exception frame read on a halt.
"""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

from zview.backend.base import CoreState, Location
from zview.kernel.unwind import Backtrace

# CFSR, HFSR, DFSR, MMFAR, BFAR and AFSR, one word each.
FAULT_STATUS = 0xE000ED28
FAULT_STATUS_WORDS = 6

# The Tag_CPU_arch of the cores that have these registers: ARMv7-M, ARMv7E-M,
# ARMv8-M Mainline and ARMv8.1-M Mainline. ARMv6-M and ARMv8-M Baseline lack them.
FAULT_STATUS_ARCHS = frozenset({10, 13, 17, 21})

# The Interrupt Control and State Register of every Cortex-M, and its field
# holding the active exception's number.
ICSR = 0xE000ED04
VECTACTIVE = 0x1FF

# The exceptions a core can stop in for good: the faults, and the SVC Zephyr raises for k_panic,
# k_oops and failed asserts.
FATAL_EXCEPTIONS = {
    2: "NMI",
    3: "HardFault",
    4: "MemManage fault",
    5: "BusFault",
    6: "UsageFault",
    7: "SecureFault",
    11: "SVCall",
}

# The other exceptions an IPSR names below 16. From 16 up it names interrupt n - 16.
SYSTEM_EXCEPTIONS = {1: "Reset", 12: "DebugMonitor", 14: "PendSV", 15: "SysTick"}

# The xPSR condition flags, by bit.
XPSR_FLAGS = ((31, "N"), (30, "Z"), (29, "C"), (28, "V"), (27, "Q"))

MMARVALID = 1 << 7
BFARVALID = 1 << 15

# Each CFSR bit that names a cause, from MMFSR (bits 0 to 7), BFSR (8 to 15) and UFSR (16 to 31).
CFSR_CAUSES = (
    (0, "instruction fetch from a region the MPU forbids"),
    (1, "data access to a region the MPU forbids"),
    (3, "MPU fault while unstacking on exception return"),
    (4, "MPU fault while stacking on exception entry"),
    (5, "MPU fault while saving the FPU state"),
    (8, "bus error on an instruction fetch"),
    (9, "precise bus error on a data access"),
    (10, "imprecise bus error on a data access"),
    (11, "bus error while unstacking on exception return"),
    (12, "bus error while stacking on exception entry"),
    (13, "bus error while saving the FPU state"),
    (16, "undefined instruction"),
    (17, "invalid state, such as a branch to an even address"),
    (18, "invalid exception return value"),
    (19, "coprocessor instruction with the coprocessor off"),
    (20, "stack overflow past the stack limit"),
    (24, "unaligned access"),
    (25, "divide by zero"),
)

HFSR_CAUSES = (
    (1, "bus error reading the vector table"),
    (30, "a fault escalated to a hard fault"),
    (31, "debug event"),
)


# The core registers read on a halt, as CoreRegisters holds them.
REGISTER_NAMES = ("r0", "r1", "sp", "lr", "pc", "xpsr", "msp", "psp")

# A function saves these registers for its caller, and the unwind restores them.
CALLEE_SAVED = tuple(f"r{n}" for n in range(4, 12))

# Zephyr's fault entry pushes its entry MSP and EXC_RETURN. With
# CONFIG_EXTRA_EXCEPTION_INFO it then pushes ten more words. Then it calls z_arm_fault.
EXTRA_INFO_WORDS = 10

# struct arch_esf has this member only in builds with CONFIG_EXTRA_EXCEPTION_INFO.
EXTRA_INFO_PATH = (("arch_esf", "extra_info"),)

# The path from _kernel to the thread that runs on CPU 0.
CURRENT_THREAD_PATH = (("z_kernel", "cpus"), ("_cpu", "current"))

# Every EXC_RETURN value has these bits set, on ARMv7-M and ARMv8-M alike.
EXC_RETURN_PREFIX = 0xFFFFFF80

# Bits of EXC_RETURN. When set, they say that the frame is on the PSP, that the
# exception came from thread mode, and that the frame holds no FPU state.
EXC_RETURN_PSP = 1 << 2
EXC_RETURN_THREAD = 1 << 3
EXC_RETURN_NO_FPU = 1 << 4

# A frame with FPU state holds 26 words: the basic eight, s0 to s15, FPSCR and a reserved word.
EXTENDED_FRAME_WORDS = 26

# The core sets xPSR bit 9 when it adds a word above the frame to align the stack.
XPSR_ALIGNED = 1 << 9

# This xPSR field holds the number of the active exception. It reads 0 in thread mode.
IPSR = 0x1FF

# The words an exception stacks on entry, from the stack pointer up: r0 to r3, r12, lr, pc, xPSR.
EXCEPTION_FRAME_WORDS = 8

# The xPSR bit that marks Thumb state, set in every frame a Cortex-M stacks.
XPSR_THUMB = 1 << 24

# Zephyr's fatal error path: a core halted in it has the faulting thread's
# exception frame still at its PSP.
FATAL_PATH = frozenset({"z_fatal_error", "k_sys_fatal_error_handler", "arch_system_halt"})

# Zephyr calls this on every fatal error, with the reason in r0 and the exception frame in r1.
FATAL_ENTRY = "z_fatal_error"

# The enums that name a fatal error's reason: the kernel's, then the arch's.
REASON_ENUMS = ("k_fatal_error_reason", "k_fatal_error_reason_arch")


class FaultError(ValueError):
    """A fault status that cannot be read: on a recording, or a core without the registers."""


@dataclass(frozen=True)
class CoreRegisters:
    """The core registers of a halted core, its ``pc`` and ``lr`` placed in the ELF."""

    r0: int
    r1: int
    sp: int
    lr: Location
    pc: Location
    xpsr: int
    msp: int
    psp: int


@dataclass(frozen=True)
class ExceptionFrame:
    """The registers an exception stacked at ``address``: where the code ran when it was taken."""

    address: int
    r0: int
    r1: int
    r2: int
    r3: int
    r12: int
    lr: Location
    pc: Location
    xpsr: int
    # The function or object each of r0 to r3 and r12 falls in, for those that fall in one.
    holders: dict[str, Location] = field(default_factory=dict)

    def is_stacked(self, is_code: Callable[[int], bool]) -> bool:
        """
        Whether the core stacked these words, as far as their values tell.
        ``is_code`` says whether an address is in a function of the ELF.
        """
        pc = self.pc.address
        return bool(self.xpsr & XPSR_THUMB) and pc & 1 == 0 and is_code(pc)


@dataclass(frozen=True)
class CoreStop:
    """
    What zview read from a halted core, at the ``z_fatal_error`` catch or on a
    halt it asked for. ``frame`` is ``None`` when no exception frame was found,
    and ``backtrace`` is ``None`` when the probe cannot read the registers an
    unwind needs. ``thread`` is the address of the k_thread that ran the code,
    or ``None`` when that thread is not known. Only a catch has a
    ``reason``, and ``reason_name`` is ``None`` when the ELF lacks the enums.
    """

    registers: CoreRegisters
    frame: ExceptionFrame | None
    backtrace: Backtrace | None
    thread: int | None
    reason: int | None = None
    reason_name: str | None = None

    @property
    def exception(self) -> str | None:
        """Return the fatal exception the core was in when it stopped, or ``None``."""
        return FATAL_EXCEPTIONS.get(self.registers.xpsr & IPSR)

    @property
    def reason_text(self) -> str | None:
        """Return the reason's name, or its number when the ELF lacks names. ``None`` on a halt."""
        if self.reason is None:
            return None
        return self.reason_name or f"reason {self.reason:#x}"


@dataclass(frozen=True)
class FaultStatus:
    """
    The fault status registers as read. ``mmfar`` and ``bfar`` are the faulting
    addresses, ``None`` unless the core marked them valid.
    """

    cfsr: int
    hfsr: int
    mmfar: Location | None
    bfar: Location | None

    @property
    def is_faulted(self) -> bool:
        return bool(self.cfsr or self.hfsr)

    @property
    def causes(self) -> tuple[str, ...]:
        """Each cause the registers name, in words."""
        cfsr = tuple(words for bit, words in CFSR_CAUSES if self.cfsr >> bit & 1)
        hfsr = tuple(words for bit, words in HFSR_CAUSES if self.hfsr >> bit & 1)
        return cfsr + hfsr


def decode(words: Sequence[int], locate: Callable[[int], Location] = Location) -> FaultStatus:
    """
    The ``FaultStatus`` of the ``FAULT_STATUS_WORDS`` read at ``FAULT_STATUS``,
    each valid address made a ``Location`` by ``locate``.
    """
    cfsr, hfsr, _dfsr, mmfar, bfar, _afsr = words
    return FaultStatus(
        cfsr=cfsr,
        hfsr=hfsr,
        mmfar=locate(mmfar) if cfsr & MMARVALID else None,
        bfar=locate(bfar) if cfsr & BFARVALID else None,
    )


def summary(status: FaultStatus) -> str:
    """One line in words: the fault, and the address it hit when the core gives one."""
    if not status.is_faulted:
        return "no fault detected"

    fault_line = "fault detected: " + ", ".join(status.causes)
    if status.mmfar is not None:
        fault_line += f", data at {hex(status.mmfar.address)} (MMFAR)"
    if status.bfar is not None:
        fault_line += f", bus at {hex(status.bfar.address)} (BFAR)"

    return fault_line


def state_notice(
    previous: CoreState | None, state: CoreState | None, fault_line: str | None
) -> str | None:
    """
    The notice for the core's run state turning from ``previous`` to
    ``state``, or ``None`` when there is nothing to say. ``fault_line`` is the
    fault summary read on a lockup, ``None`` where it could not be read.
    """
    is_quiet = state is previous or state is None
    if is_quiet or (previous is None and state is CoreState.RUNNING):
        return None

    return next(
        text
        for applies, text in (
            (
                state is CoreState.LOCKED_UP and fault_line is not None,
                f"the core locked up: {fault_line}",
            ),
            (state is CoreState.RUNNING, "the core runs again"),
            (True, f"the core is {state.value}"),
        )
        if applies
    )


def stuck_exception(previous: int | None, active: int | None) -> int | None:
    """
    The fatal exception the core stays in across two polls, from the
    VECTACTIVE read at the previous poll and at this one, or ``None``.
    ``None`` reads are polls where it could not be read.
    """
    is_stuck = active == previous and active in FATAL_EXCEPTIONS
    return active if is_stuck else None


def place(location: Location) -> str:
    """Return ``location`` as symbol+offset, as the symbol alone at offset 0, or as its address."""
    places = (
        (location.symbol is None, f"{location.address:#x}"),
        (location.offset == 0, location.symbol),
        (True, f"{location.symbol}+{location.offset:#x}"),
    )
    return next(text for is_case, text in places if is_case)


def fatal_notice(stop: CoreStop) -> str:
    """One line about the fatal error that ``stop`` caught, for the message log and the MCP."""
    return f"the core stopped on a fatal error: {fatal_cause(stop)}"


def fatal_cause(stop: CoreStop) -> str | None:
    """Say which fatal error ``stop`` caught and where. ``None`` for a halt on request."""
    if stop.reason_text is None:
        return None
    if stop.frame is None:
        return f"{stop.reason_text}, with no exception frame"
    return f"{stop.reason_text}, detected in {place(stop.frame.pc)}"


def is_thread_known(
    registers: CoreRegisters, frame: ExceptionFrame | None, backtrace: Backtrace | None
) -> bool:
    """
    Tell whether the kernel's current thread ran the stopped code. It did
    when the core halted in thread mode. When the core halted in an
    exception, it did only if the exception frame passed its check and the
    EXC_RETURN says the exception came from thread mode.
    """
    if registers.xpsr & IPSR == 0:
        return True
    if frame is None or backtrace is None or backtrace.exc_return is None:
        return False
    return bool(backtrace.exc_return & EXC_RETURN_THREAD)


def stop_notes(stop: CoreStop) -> tuple[str, ...]:
    """
    Return one sentence for each part ``stop`` lacks, saying why it lacks it.
    The parts are the backtrace, the exception frame and the thread.
    """
    notes = [
        text
        for lacks, text in (
            (
                stop.backtrace is None,
                "The probe cannot read the registers an unwind needs, so ZView has no backtrace.",
            ),
            (
                stop.frame is None,
                "ZView found no exception frame, or the words it found failed the frame check.",
            ),
        )
        if lacks
    ]
    if stop.thread is not None:
        return tuple(notes)

    backtrace = stop.backtrace
    thread_notes = (
        (
            is_thread_known(stop.registers, stop.frame, backtrace),
            "The ELF does not name the kernel's current thread.",
        ),
        (stop.frame is None, "Without the frame, ZView cannot tell which thread ran the code."),
        (backtrace is None, "Without a backtrace, ZView cannot tell which thread ran the code."),
        (
            backtrace is not None and backtrace.exc_return is None,
            "The walk found no exception entry, so ZView cannot tell which thread ran the code.",
        ),
        (True, "The fault came from an interrupt, so no thread ran the code."),
    )
    notes.append(next(text for applies, text in thread_notes if applies))
    return tuple(notes)


def file_line(location: Location) -> str | None:
    """Return the file name and line of ``location``, or ``None`` when the ELF has none."""
    if location.site is None:
        return None
    path, line = location.site
    return f"{path.split('/')[-1]}:{line}"


def where(location: Location) -> str:
    """Return ``location`` as symbol+offset, with its file name and line when the ELF has them."""
    site = file_line(location)
    return place(location) if site is None else f"{place(location)} ({site})"


def state_text(state: str, handler: str | None) -> str:
    """Return the run state ``Core.run_state`` gives, and its stuck ``handler``, as words."""
    return {
        "stuck": f"stuck in its {handler} handler",
        "locked_up": "locked up",
        "halted": "halted",
        "running": "running",
    }[state]


def thread_name(threads: Sequence, address: int | None) -> str | None:
    """Return the name of the thread row at ``address`` in ``threads``, or ``None``."""
    return next((t.name for t in threads if t.location.address == address), None)


def exception_name(number: int) -> str:
    """Return the name of exception ``number``, as the IPSR gives it."""
    names = (
        (number == 0, "Thread mode"),
        (number >= 16, f"IRQ {number - 16}"),
        (number in FATAL_EXCEPTIONS, FATAL_EXCEPTIONS.get(number)),
        (True, SYSTEM_EXCEPTIONS.get(number, f"exception {number}")),
    )
    return next(name for is_case, name in names if is_case)


def xpsr_text(xpsr: int) -> str:
    """Return a stacked xPSR as words: the exception the code ran in, and the flags set."""
    flags = [flag for bit, flag in XPSR_FLAGS if xpsr >> bit & 1]
    return ", ".join([exception_name(xpsr & IPSR), *flags])


def register_place(value: int, holder: Location | None, threads: Sequence) -> str | None:
    """
    Return where a scratch register's ``value`` falls, as words for the core
    view, or ``None`` to show the value alone. ``holder`` is the function or
    object of the ELF that holds the value, and ``threads`` the thread rows,
    each with its ``name``, ``stack_start``, ``stack_size`` and the
    ``location`` of its k_thread.
    """
    if holder is None:
        start, in_holder = None, None
    else:
        start, in_holder = holder.address - holder.offset, f"in {place(holder)}"
    in_stack = next(
        (
            f"in {t.name}'s stack"
            for t in threads
            if t.stack_start is not None
            and t.stack_size
            and t.stack_start <= value < t.stack_start + t.stack_size
        ),
        None,
    )
    in_thread = next(
        (f"in {t.name}'s thread" for t in threads if t.location.address == start), None
    )
    return in_stack or in_thread or in_holder


def stop_facts(stop: CoreStop, name: str | None = None) -> list[tuple[str, str]]:
    """
    Return the stop's facts as (title, value) pairs: its reason, exception,
    thread and place. The thread reads as ``name`` when given, else as its
    address.
    """
    facts = [("Reason", stop.reason_text), ("Exception", stop.exception)]
    if stop.thread is not None:
        facts.append(("Thread", name or f"0x{stop.thread:08x}"))
    if stop.reason is not None and stop.frame is not None:
        facts.append(("Detected in", where(stop.frame.pc)))
    else:
        facts.append(("Halted in", where(stop.registers.pc)))
    return [(title, value) for title, value in facts if value is not None]


def core_to_json(
    state: str, handler: str | None, stop: CoreStop | None, thread_name: str | None = None
) -> dict:
    """Return the core's state, stuck handler and stop as JSON."""
    stop_json = None
    if stop is not None:
        stop_json = asdict(stop) | {"exception": stop.exception, "thread_name": thread_name}
    return {"state": state, "handler": handler, "stop": stop_json}


def core_lines(
    state: str, handler: str | None, stop: CoreStop | None, thread_name: str | None = None
) -> list[str]:
    """Return the core's state as one line, then the stop's facts and calls, one line each."""
    lines = [f"core: {state_text(state, handler)}"]
    if stop is None:
        return lines

    facts = stop_facts(stop, thread_name)
    titled = ("Thread", "Detected in", "Halted in")
    words = [f"{title.lower()} {value}" if title in titled else value for title, value in facts]
    lines.append("stop: " + ", ".join(words))
    calls = stop.backtrace.calls if stop.backtrace is not None else ()
    for i, call in enumerate(calls):
        if call.is_exception_entry:
            lines.append("  --- exception entry ---")
        lines.append(f"  #{i} {where(call.location)}")
    return lines
