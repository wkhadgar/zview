# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""The Cortex-M fault status registers: where they are, and what their bits say."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from zview.backend.base import CoreState, Location

# CFSR, HFSR, DFSR, MMFAR, BFAR and AFSR, one word each.
FAULT_STATUS = 0xE000ED28
FAULT_STATUS_WORDS = 6

# The Tag_CPU_arch of the cores that have these registers: ARMv7-M, ARMv7E-M,
# ARMv8-M Mainline and ARMv8.1-M Mainline. ARMv6-M and ARMv8-M Baseline lack them.
FAULT_STATUS_ARCHS = frozenset({10, 13, 17, 21})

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


class FaultError(ValueError):
    """A fault status that cannot be read: on a recording, or a core without the registers."""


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
