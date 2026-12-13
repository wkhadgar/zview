# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest

from zview.kernel import fault
from zview.kernel.unwind import LR, PC, SP, unwind
from zview.orchestrator import ZScraper

# Each function spans 0x100 bytes: f1 at 0x100, f2 at 0x200, f3 at 0x300.
# f1 and f2 push LR at CFA - 4 with an 8-byte frame. f3 has no rule.
RULES = {1: (SP, 8, ((LR, -4),)), 2: (SP, 8, ((LR, -4),))}


def _unwind(memory, cross=lambda regs: None, rules=RULES, registers=None):
    return unwind(
        registers or {SP: 0x1000, LR: 0, PC: 0x110},
        lambda at: rules.get(at // 0x100),
        memory.__getitem__,
        lambda at: 0x100 <= at < 0x400,
        cross,
    )


def _walk(memory, cross=lambda regs: None, rules=RULES):
    return [call[:3] for call in _unwind(memory, cross, rules)]


def test_the_walk_follows_each_saved_return_to_a_function_without_a_rule():
    calls = _walk({0x1004: 0x221, 0x100C: 0x331})

    assert calls == [(0x110, False, False), (0x221, True, False), (0x331, True, False)]


def test_the_walk_stops_at_a_caller_that_saved_no_return_address():
    rules = RULES | {2: (SP, 8, ())}

    calls = _walk({0x1004: 0x221}, rules=rules)

    assert calls == [(0x110, False, False), (0x221, True, False)]


def test_the_walk_stops_at_a_return_outside_code():
    assert _walk({0x1004: 0x9001}) == [(0x110, False, False)]


def test_the_walk_stops_when_the_stack_would_shrink():
    calls = _walk({0xFF4: 0x221}, rules={1: (SP, -8, ((LR, -4),))})

    assert calls == [(0x110, False, False)]


def test_the_walk_crosses_into_the_interrupted_code_where_no_rule_applies():
    def cross(regs):
        return regs | {SP: 0x2000, PC: 0x150} if regs[SP] < 0x2000 else None

    calls = _walk({0x1004: 0x221, 0x100C: 0x331, 0x2004: 0x9001}, cross)

    assert calls[3:] == [(0x150, False, True)]


def _pair_scraper(words: dict[int, int], is_extra_info: bool) -> ZScraper:
    scraper = object.__new__(ZScraper)
    scraper._extra_info_bytes = 4 * fault.EXTRA_INFO_WORDS if is_extra_info else 0
    scraper._m_scraper = MagicMock()
    scraper._m_scraper.direct.read32 = lambda at, n: [words.get(at + 4 * i, 0) for i in range(n)]
    return scraper


PAIR_AT_0 = {0x1000: 0x1008, 0x1004: 0xFFFFFFFD}
PAIR_AT_40 = {0x1028: 0x1030, 0x102C: 0xFFFFFFBC}


@pytest.mark.parametrize(
    ("words", "is_extra_info", "pair"),
    [
        (PAIR_AT_0, False, (0xFFFFFFFD, 0x1008)),
        (PAIR_AT_40, True, (0xFFFFFFBC, 0x1030)),
        (PAIR_AT_0 | PAIR_AT_40, True, (0xFFFFFFBC, 0x1030)),
        (PAIR_AT_40, False, None),
        ({0x1000: 0x2000, 0x1004: 0xFFFFFFFD}, False, None),
        ({0x1000: 0x1008, 0x1004: 0x10002291}, False, None),
    ],
    ids=[
        "no extra info",
        "extra info",
        "extra info ignores a match at 0",
        "pair where the build puts none",
        "msp elsewhere",
        "no exc_return",
    ],
)
def test_zephyrs_entry_pair_counts_only_where_the_build_puts_it(words, is_extra_info, pair):
    assert _pair_scraper(words, is_extra_info)._entry_pair(0x1000) == pair


def test_the_walk_crosses_where_a_return_lands_outside_known_code():
    def cross(regs):
        return regs | {SP: 0x2000, PC: 0x150} if regs[SP] < 0x2000 else None

    calls = _walk({0x1004: 0x9001, 0x2004: 0x9001}, cross)

    assert calls == [(0x110, False, False), (0x150, False, True)]


def test_a_caller_reads_the_registers_its_callee_saved_and_carries_the_rest():
    rules = {1: (SP, 8, ((LR, -4), (4, -8)))}
    registers = {0: 7, 4: 0x44, 5: 0x55, SP: 0x1000, LR: 0, PC: 0x110}

    caller = _unwind({0x1004: 0x221, 0x1000: 0x99}, rules=rules, registers=registers)[1]

    _, _, _, known, read = caller
    assert known == {4: 0x99, 5: 0x55, SP: 0x1008, PC: 0x221}
    assert read == {4, SP, PC}
