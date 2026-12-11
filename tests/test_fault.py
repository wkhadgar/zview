# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest

from zview.backend.base import Location
from zview.kernel.fault import BFARVALID, MMARVALID, FaultError, decode, summary
from zview.orchestrator import ZScraper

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
    scraper._m_scraper.read32.assert_not_called()
