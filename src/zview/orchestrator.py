# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""ZScraper: backend + ELF + kernel groups, read one frame at a time."""

import contextlib
from typing import Literal

from zview.backend.base import AbstractScraper, CoreState, ProbeUnsupported
from zview.backend.elf_inspector import ElfInspector
from zview.backend.image import verify_target_image
from zview.kernel import compat, fault
from zview.kernel.fault import (
    CoreRegisters,
    CoreStop,
    ExceptionFrame,
    FaultError,
    FaultStatus,
)
from zview.kernel.group import Group
from zview.kernel.groups import GROUPS
from zview.kernel.layout import KernelLayout
from zview.kernel.object_names import label_instances
from zview.kernel.session import Session
from zview.kernel.symbols import SymbolError, decode, type_name
from zview.kernel.unwind import LR, PC, SP, Backtrace, Call, unwind
from zview.selection import Selection


class ZScraper:
    # What a frame reads.
    selection: Selection = Selection()

    def __init__(self, meta_scraper: AbstractScraper, elf_path):
        self._m_scraper: AbstractScraper = meta_scraper
        # The core is halted by ``halt``, until ``resume``.
        self.is_held = False
        # Where ``catch_fatal`` put its breakpoint. None once it is cleared.
        self._catch_at: int | None = None

        self._load_elf(elf_path)

    def reload_elf(self) -> None:
        """Re-parse the ELF at the same path and rebuild everything derived from it."""
        self._load_elf(self.elf_path)

    @property
    def is_live(self) -> bool:
        """Whether the session reads a target rather than a recording."""
        return self._m_scraper.is_live

    def connect(self) -> None:
        """Connect to the target, unless connected."""
        if not self._m_scraper.is_connected:
            self._m_scraper.connect()

    def reattach(self) -> None:
        """Disconnect, re-parse the ELF, reconnect, and check the target runs it."""
        self.release()
        self._m_scraper.disconnect()
        self.reload_elf()
        self._m_scraper.connect()
        verify_target_image(self._m_scraper, self.elf_path)

    def _load_elf(self, elf_path) -> None:
        """Parse ``elf_path`` and resolve the layout and the groups it provides."""
        self.elf_path = elf_path
        self._elf_inspector: ElfInspector = ElfInspector(elf_path)
        self._endianess: Literal["little", "big"] = (
            "little" if self._elf_inspector._is_little_endian else "big"
        )
        self._m_scraper.endianess = "<" if self._endianess == "little" else ">"

        # One instance of each group for this ELF, in the order a frame reads
        # them. Per group key, ``available`` tells whether the group is read and
        # ``rows`` has the rows its discover found.
        self.groups: dict[str, Group] = {cls.key: cls() for cls in GROUPS}
        self.available: dict[str, bool] = {}
        self.rows: dict[str, dict] = {key: {} for key in self.groups}
        self.parts: set[str] = set()

        # Built Zephyr version (when the ELF is in its build tree) and the wait
        # queue layout.
        self.zephyr_version: str | None = compat.detect_zephyr_version(elf_path)
        self.waitq_flavor: compat.WaitQFlavor = compat.waitq_flavor(self._elf_inspector)
        # Zephyr's fault entry pushes this many bytes of extra info below its EXC_RETURN pair.
        extra_info = compat.resolve_offset(self._elf_inspector, (fault.EXTRA_INFO_PATH,))
        self._extra_info_bytes = 0 if extra_info is None else 4 * fault.EXTRA_INFO_WORDS

        self._layout = self._resolve_layout()
        # Each group's live parts start on. A replay keeps only those its recording names.
        self.parts = {
            part for group in self.groups.values() for part in group.live_parts(self._session())
        }
        self._restrict_features_to_recording()

        if not self._m_scraper.is_live:
            self.capture_all()

        self.reset_runtime_state()

    def _resolve_layout(self) -> KernelLayout:
        """Resolve each group's tables; a group whose required tables miss is not read."""
        elf = self._elf_inspector

        fields: dict = {}
        for group in self.groups.values():
            required = [compat.resolve_fields(elf, table) for table in group.required]
            self.available[group.key] = None not in required
            for found in (t for t in required if t is not None):
                fields.update(found)
            for table in group.optional:
                fields.update(compat.resolve_fields(elf, table) or {})

        return KernelLayout(**fields)

    def discover(self) -> None:
        """
        Find each available group's rows on the target; a group with none is
        not read. Runs after connect, and again on a refresh.
        """
        session = self._session()
        for group in self.groups.values():
            if self.available[group.key]:
                self.rows[group.key] = group.discover(session)
                self.available[group.key] = bool(self.rows[group.key])

    def _session(self) -> Session:
        """What the groups read with, as of now."""
        return Session(
            scraper=self._m_scraper,
            elf=self._elf_inspector,
            layout=self._layout,
            waitq_flavor=self.waitq_flavor,
            rows=self.rows,
            parts=frozenset(self.parts),
        )

    def capture_all(self) -> None:
        """Read every detail a view may ask for, as a recording holds them all."""
        for group in self.groups.values():
            group.capture_all()

    def _restrict_features_to_recording(self) -> None:
        """
        Limit a replayed session to the features and the selection its recording
        captured.

        Replay matches a strict read sequence. A recording with no feature list
        predates the primitives and is treated as threads and heaps only.
        """
        if self._m_scraper.is_live:
            return

        self.selection = getattr(self._m_scraper, "selection", None) or Selection()
        features = getattr(self._m_scraper, "features", None)
        if features is None:
            return

        for group in self.groups.values():
            self.available[group.key] = self.available[group.key] and group.key in features
        self.parts &= set(features)

    def active_features(self) -> tuple[str, ...]:
        """The features this session polls, as recorded in a recording header."""
        features: list[str] = []
        # A group read, then each of its parts that is on.
        for group in self.groups.values():
            if self.available[group.key]:
                features += [group.key, *(part for part in group.parts if part in self.parts)]
        return tuple(features)

    def absent_features(self) -> tuple[str, ...]:
        """One notice per capability the build's Kconfig leaves out."""
        session = self._session()
        return tuple(notice for group in self.groups.values() for notice in group.notices(session))

    def decl_site(self, address: int) -> tuple[str, int] | None:
        """``(path, line)`` where the object at ``address`` is declared, if known."""
        return self._elf_inspector.decl_site(address)

    def function_site(self, address: int) -> tuple[str, int] | None:
        """``(path, line)`` where the function at ``address`` is defined, if known."""
        return self._elf_inspector.function_site(address)

    def check_selection(self, selection: Selection) -> None:
        """Raises ``ValueError`` when ``selection`` names a group no frame holds."""
        mentioned = {
            *(selection.groups or ()),
            *(scope for scope, _ in (*selection.include, *selection.exclude) if scope is not None),
        }
        if unknown := mentioned - set(self.groups):
            named, known = ", ".join(sorted(unknown)), ", ".join(self.groups)
            raise ValueError(f"Unknown group {named}; choose from {known}.")

    def unmatched(self, selection: Selection) -> tuple[str, ...]:
        """One notice per pattern of ``selection`` that names no discovered row."""
        return selection.unmatched(
            {
                key: [label for label, _ in label_instances(self.rows[key])]
                for key in self.groups
                if self.available[key]
            }
        )

    def read_symbol(self, name: str, max_bytes: int) -> dict:
        """
        Read the global ``name``, or ``FILE:NAME`` for one of several statics,
        whole and decoded from its DWARF type. Raises ``SymbolError`` when it is
        unknown, ambiguous, over ``max_bytes`` or of a type zview cannot decode.
        """
        file, _, symbol = name.rpartition(":")
        found = [
            (at, type_offset, site)
            for at, type_offset, site in self._elf_inspector.globals_named(symbol)
            if not file or (site is not None and site[0].endswith(file))
        ]
        if not found:
            raise SymbolError(f"No global named {name} has an address in this ELF.")
        if len(found) > 1:
            where = ", ".join(f"{site[0]}:{site[1]}" if site else hex(at) for at, _, site in found)
            raise SymbolError(f"Several globals are named {symbol}: {where}. Ask for FILE:NAME.")

        address, type_offset, site = found[0]
        types = self._elf_inspector.types
        size = self._elf_inspector.type_size(type_offset)
        if not size:
            raise SymbolError(f"zview cannot size {symbol}, a {type_name(types, type_offset)}.")
        if size > max_bytes:
            raise SymbolError(f"{symbol} is {size} bytes, over the {max_bytes}-byte limit.")

        with self._direct_batch() as probe:
            data = bytes(probe.read_bytes(address, size))
        is_little = self._endianess == "little"
        return {
            "name": symbol,
            "address": address,
            "size": size,
            "type": type_name(types, type_offset),
            "site": site,
            "value": decode(types, self._elf_inspector.type_size, type_offset, data, is_little),
        }

    def read_fault(self) -> FaultStatus:
        """
        Read the Cortex-M fault status registers once. Raises ``FaultError`` when
        the ELF is not for a core that has them.
        """
        if self._elf_inspector.cpu_arch not in fault.FAULT_STATUS_ARCHS:
            raise FaultError("This build's core has no fault status registers to read.")

        with self._direct_batch() as probe:
            words = probe.read32(fault.FAULT_STATUS, fault.FAULT_STATUS_WORDS)
        return fault.decode(words, self._elf_inspector.locate)

    @contextlib.contextmanager
    def _direct_batch(self):
        """Read the probe directly, outside the recording, inside one batch."""
        probe = self._m_scraper.direct
        probe.begin_batch()
        try:
            yield probe
        finally:
            probe.end_batch()

    def _is_code(self, address: int) -> bool:
        """Tell whether ``address`` falls inside a function the ELF knows."""
        return self._elf_inspector.containing_function(address) is not None

    def core_state(self) -> CoreState | None:
        """The core's run state as the probe sees it, ``None`` where it cannot tell."""
        return self._m_scraper.core_state()

    def active_exception(self) -> int | None:
        """
        The number of the exception the core runs, 0 in thread mode, read
        without a halt. ``None`` on a recording or a core that is no Cortex-M.
        """
        if not self.is_live or self._elf_inspector.cpu_arch is None:
            return None

        with self._direct_batch() as probe:
            return probe.read32(fault.ICSR, 1)[0] & fault.VECTACTIVE

    def halt(self) -> None:
        """Stop the core until ``resume``; a frame then reads it as it stopped."""
        self._m_scraper.direct.halt()
        self.is_held = True

    def resume(self) -> None:
        """Let the core run again after a ``halt``."""
        self._m_scraper.direct.resume()
        self.is_held = False

    def read_registers(self) -> CoreRegisters:
        """The core registers of the halted core, its ``pc`` and ``lr`` placed in the ELF."""
        words = self._m_scraper.direct.read_core_registers(fault.REGISTER_NAMES)
        values = dict(zip(fault.REGISTER_NAMES, words, strict=True))
        elf = self._elf_inspector
        placed = {"lr": elf.locate_return(values["lr"]), "pc": elf.locate(values["pc"])}
        return CoreRegisters(**values | placed)

    def read_exception_frame(self, registers: CoreRegisters) -> ExceptionFrame | None:
        """
        The faulting thread's exception frame, read at its PSP when the core
        halted in Zephyr's fatal error path. ``None`` elsewhere, or when the
        words there do not hold a frame.
        """
        if registers.pc.symbol not in fault.FATAL_PATH:
            return None
        return self._frame_at(registers.psp)

    def backtrace(self, registers: CoreRegisters) -> Backtrace:
        """Unwind the halted core from ``registers`` with the CFI in the ELF."""
        elf = self._elf_inspector
        direct = self._m_scraper.direct
        callee = direct.read_core_registers(fault.CALLEE_SAVED)
        regs = {0: registers.r0, 1: registers.r1, SP: registers.sp}
        regs |= dict(zip(range(4, 12), callee, strict=True))
        regs |= {LR: registers.lr.address, PC: registers.pc.address}
        exc_returns: list[int] = []

        def cross(regs: dict[int, int]) -> dict[int, int] | None:
            pair = self._entry_pair(regs[SP])
            if pair is None:
                return None
            exc_returns.append(pair[0])
            return self._cross_exception(regs, pair, registers.psp)

        calls = unwind(
            regs,
            elf.unwind_rule,
            lambda at: direct.read32(at, 1)[0],
            self._is_code,
            cross,
        )
        return Backtrace(
            tuple(
                Call(elf.locate_return(pc) if is_return else elf.locate(pc), is_entry)
                for pc, is_return, is_entry in calls
            ),
            exc_returns[0] if exc_returns else None,
        )

    def _cross_exception(
        self, regs: dict[int, int], pair: tuple[int, int], psp: int
    ) -> dict[int, int] | None:
        """
        Read the registers of the code that an exception interrupted, from the
        frame the core stacked. ``pair`` is Zephyr's pushed EXC_RETURN and
        entry MSP. Return ``None`` when the stack holds no valid frame.
        """
        exc_return, msp = pair
        frame = self._frame_at(psp if exc_return & fault.EXC_RETURN_PSP else msp)
        if frame is None:
            return None
        is_thread = bool(exc_return & fault.EXC_RETURN_THREAD)
        if is_thread != (frame.xpsr & fault.IPSR == 0):
            return None

        words = (
            fault.EXCEPTION_FRAME_WORDS
            if exc_return & fault.EXC_RETURN_NO_FPU
            else fault.EXTENDED_FRAME_WORDS
        )
        sp = frame.address + 4 * words + (4 if frame.xpsr & fault.XPSR_ALIGNED else 0)
        stacked = {0: frame.r0, 1: frame.r1, 2: frame.r2, 3: frame.r3, 12: frame.r12}
        return regs | stacked | {SP: sp, LR: frame.lr.address, PC: frame.pc.address}

    def _entry_pair(self, sp: int) -> tuple[int, int] | None:
        """
        Read the entry MSP and EXC_RETURN that Zephyr's fault entry pushed
        above ``sp``. Return ``(exc_return, msp)``, or ``None`` when the two
        words there are not that pair.
        """
        at = sp + self._extra_info_bytes
        msp, exc_return = self._m_scraper.direct.read32(at, 2)
        # The entry read the MSP before it pushed the pair, so the MSP sits just above it.
        is_pushed_msp = msp == at + 8
        is_exc_return = exc_return & fault.EXC_RETURN_PREFIX == fault.EXC_RETURN_PREFIX
        return (exc_return, msp) if is_pushed_msp and is_exc_return else None

    def _frame_at(self, address: int) -> ExceptionFrame | None:
        """Read an exception frame at ``address``. ``None`` if the words there are not one."""
        elf = self._elf_inspector
        words = self._m_scraper.direct.read32(address, fault.EXCEPTION_FRAME_WORDS)
        r0, r1, r2, r3, r12, lr, pc, xpsr = words
        frame = ExceptionFrame(
            address, r0, r1, r2, r3, r12, elf.locate_return(lr), elf.locate(pc), xpsr
        )
        return frame if frame.is_stacked(self._is_code) else None

    def catch_fatal(self) -> None:
        """
        Set a breakpoint on ``z_fatal_error``. Raises ``FaultError`` on a
        recording or when the ELF has no ``z_fatal_error``, and
        ``ProbeUnsupported`` when the probe cannot set breakpoints.
        """
        if not self.is_live:
            raise FaultError("A recording has no core to catch a fatal error on.")
        try:
            entry = self._elf_inspector.get_symbol_info(fault.FATAL_ENTRY, "address")[0]
        except LookupError:
            raise FaultError(f"The ELF has no {fault.FATAL_ENTRY}.") from None
        self._m_scraper.direct.set_breakpoint(entry & ~1)
        self._catch_at = entry & ~1

    def caught_fatal(self) -> CoreStop | None:
        """
        Check whether the core stopped at the ``catch_fatal`` breakpoint. If
        it did, mark it held, clear the breakpoint and return the stop with
        Zephyr's reason. If it stopped anywhere else, return ``None`` and leave
        it alone.
        """
        registers = self.read_registers()
        if self._catch_at is None or registers.pc.address != self._catch_at:
            return None

        self.is_held = True
        self._clear_catch()
        return self.read_stop(registers, self._frame_at(registers.r1), registers.r0)

    def read_stop(
        self, registers: CoreRegisters, frame: ExceptionFrame | None, reason: int | None = None
    ) -> CoreStop:
        """
        Read what the halted core holds beyond ``registers``: its backtrace,
        and the thread that ran the stopped code when that thread is known.
        """
        backtrace = None
        with contextlib.suppress(ProbeUnsupported):
            backtrace = self.backtrace(registers)
        is_known = self._is_thread_known(registers, frame, backtrace)
        thread = self._current_thread() if is_known else None
        reason_name = None
        if reason is not None:
            reason_name = self._elf_inspector.enumerators(*fault.REASON_ENUMS).get(reason)
        return CoreStop(registers, frame, backtrace, thread, reason, reason_name)

    @staticmethod
    def _is_thread_known(
        registers: CoreRegisters, frame: ExceptionFrame | None, backtrace: Backtrace | None
    ) -> bool:
        """
        Tell whether the kernel's current thread is the one that ran the
        stopped code. A core halted in thread mode ran its current thread. A
        core halted in an exception names it only when the exception frame
        passed its check and the EXC_RETURN says the exception came from
        thread mode.
        """
        if registers.xpsr & fault.IPSR == 0:
            return True
        if frame is None or backtrace is None or backtrace.exc_return is None:
            return False
        return bool(backtrace.exc_return & fault.EXC_RETURN_THREAD)

    def _current_thread(self) -> int | None:
        """Read the address of the kernel's current thread. ``None`` when the ELF lacks it."""
        elf = self._elf_inspector
        offset = compat.resolve_offset(elf, (fault.CURRENT_THREAD_PATH,))
        if offset is None:
            return None
        try:
            kernel = elf.get_symbol_info("_kernel", "address")[0]
        except LookupError:
            return None
        return self._m_scraper.direct.read32(kernel + offset, 1)[0] or None

    def _clear_catch(self) -> None:
        """Remove the ``catch_fatal`` breakpoint, if one is set."""
        if self._catch_at is not None:
            with contextlib.suppress(Exception):
                self._m_scraper.direct.clear_breakpoint(self._catch_at)
            self._catch_at = None

    def _poll_groups(self) -> dict:
        """
        Read every group the selection reads, in order. A failed
        read raises, and the frame is dropped.

        Wait queues are walked only on the ``simple`` layout; otherwise
        ``waiters`` is ``None``.
        """
        frame: dict = {}
        session = self._session()
        for group in self.groups.values():
            if not self.available[group.key]:
                continue
            if not self.selection.reads_group(group.key):
                # When the group is read again, it seeds its baselines afresh, not from
                # before the gap.
                group.reset()
                continue

            # Matched against the labels the rows will carry.
            selected = {
                label: [address]
                for label, address in label_instances(self.rows[group.key])
                if self.selection.reads(group.key, label)
            }
            frame[group.key] = list(group.walk(session, selected).values())

        return frame

    def read_frame(self) -> dict:
        """The groups of one frame, read in one batch of the backend."""
        self._m_scraper.begin_batch()
        try:
            return self._poll_groups()
        finally:
            with contextlib.suppress(Exception):
                self._m_scraper.end_batch()

    def __enter__(self):
        self._m_scraper.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        self._m_scraper.__exit__(exc_type, exc_val, exc_tb)

    def release(self) -> None:
        """Clear zview's breakpoint, and resume the core if zview halted it."""
        self._clear_catch()
        if self.is_held:
            with contextlib.suppress(Exception):
                self.resume()
            self.is_held = False

    def read_variable(self, var_name: str) -> list:
        self.connect()

        var_addresses = self._elf_inspector.get_symbol_info(var_name, "address")
        var_sizes = self._elf_inspector.get_symbol_info(var_name, "size")

        return [
            self._m_scraper.read8(var_address, var_size)
            for var_address, var_size in zip(var_addresses, var_sizes, strict=True)
        ]

    def reset_runtime_state(self) -> None:
        """Clear the watermark cache and each group's baselines; the next poll seeds them."""
        self._m_scraper.watermark_cache.clear()
        for group in self.groups.values():
            group.reset()
