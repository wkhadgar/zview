# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Unwind a halted Cortex-M core through its callers with the CFI rules in the ELF."""

from collections.abc import Callable
from dataclasses import dataclass

from zview.backend.base import Location
from zview.backend.elf_inspector import Rule

SP, LR, PC = 13, 14, 15

# zview stops a backtrace after this many calls.
MAX_CALLS = 32


@dataclass(frozen=True)
class Call:
    """
    One function in a backtrace and the place where it runs.
    ``is_exception_entry`` marks code that an exception interrupted. Its place
    is the interrupted instruction, not a return address.
    """

    location: Location
    is_exception_entry: bool = False


@dataclass(frozen=True)
class Backtrace:
    """
    The calls on a halted core's stack, innermost first. ``exc_return`` is the
    EXC_RETURN value of the exception entry the walk reached, or ``None``.
    """

    calls: tuple[Call, ...]
    exc_return: int | None = None


def unwind(
    registers: dict[int, int],
    rule_at: Callable[[int], Rule | None],
    read_word: Callable[[int], int],
    is_code: Callable[[int], bool],
    cross: Callable[[dict[int, int]], dict[int, int] | None],
) -> list[tuple[int, bool, bool]]:
    """
    Unwind from ``registers``, keyed by register number. Each step reads the
    caller's registers where the CFI rule saved them. Where no rule applies,
    or a return lands outside known code, ``cross`` takes the registers there
    and returns those of the interrupted code, or ``None`` to stop.

    Return ``(pc, is_return, is_exception_entry)`` for each call.
    """
    regs = dict(registers)
    calls = [(regs[PC], False, False)]
    is_return = False
    while len(calls) < MAX_CALLS:
        pc = regs[PC]
        rule = rule_at((pc & ~1) - 1 if is_return else pc)
        if rule is not None:
            # A function that made a call saved its LR. One that saved none is the outermost.
            if is_return and all(register != LR for register, _ in rule[2]):
                break
            caller = _caller(regs, rule, read_word)
            if caller is None:
                break
            if is_code((caller[PC] & ~1) - 1):
                regs, is_return = caller, True
                calls.append((regs[PC], True, False))
                continue
            regs = caller
        crossed = cross(regs)
        if crossed is None:
            break
        regs, is_return = crossed, False
        calls.append((regs[PC], False, True))
    return calls


def _caller(regs: dict[int, int], rule: Rule, read_word: Callable[[int], int]) -> dict | None:
    """
    Read the caller's registers by ``rule``. Return ``None`` when the rule
    needs a register the walk does not know, or the stack would not grow.
    """
    cfa_register, cfa_offset, saved = rule
    if cfa_register not in regs:
        return None
    cfa = regs[cfa_register] + cfa_offset
    caller = dict(regs)
    for register, offset in saved:
        caller[register] = read_word(cfa + offset)
    caller[SP] = cfa
    caller[PC] = caller[LR]
    if cfa < regs[SP] or (cfa == regs[SP] and caller[PC] == regs[PC]):
        return None
    return caller
