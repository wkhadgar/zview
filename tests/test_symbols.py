# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

import struct
from unittest.mock import MagicMock

import pytest

from zview.backend.elf_inspector import _TypeGraph
from zview.kernel.symbols import SymbolError, decode, type_name
from zview.orchestrator import ZScraper

INT8, UINT32, FLOAT, CHAR, STATE, FLAGS, NAME, GRID, MODE, BITS = range(1, 11)
TYPES = {
    INT8: ("scalar", 1, "signed", "int8_t", ()),
    UINT32: ("scalar", 4, "unsigned", "uint32_t", ()),
    FLOAT: ("scalar", 4, "float", "float", ()),
    CHAR: ("scalar", 1, "unsigned_char", "char", ()),
    STATE: ("scalar", 1, "enum", "state", ((0, "IDLE"), (2, "BUSY"))),
    NAME: ("array", CHAR, (8,)),
    GRID: ("array", INT8, (2, 2)),
    MODE: ("alias", STATE, "mode_t"),
    # A signed 3-bit field at bit 4, beside an unsigned 4-bit one at bit 0.
    BITS: (
        "struct",
        "bits",
        1,
        (("low", 0, UINT32, 4, 0), ("high", 0, INT8, 3, 4)),
        False,
    ),
}


def _size(offset: int) -> int:
    graph = _TypeGraph()
    graph.types = TYPES
    return graph.size(offset)


def _decode(offset: int, data: bytes):
    return decode(TYPES, _size, offset, data, little=True)


def test_an_enum_keeps_its_value_beside_the_enumerator_through_a_typedef():
    assert _decode(MODE, b"\x02") == {"value": 2, "name": "BUSY"}
    assert _decode(STATE, b"\x07") == {"value": 7, "name": None}


def test_a_signed_bitfield_takes_its_sign_from_its_top_bit():
    # low 0b1010, high 0b110: -2 as 3 signed bits.
    assert _decode(BITS, bytes([0b0110_1010])) == {"low": 10, "high": -2}


def test_a_char_array_is_text_to_its_first_nul():
    assert _decode(NAME, b"main\0xyz") == "main"


def test_a_two_dimensional_array_is_lists_of_rows():
    assert _decode(GRID, bytes([1, 255, 3, 4])) == [[1, -1], [3, 4]]


def test_a_float_reads_in_the_targets_byte_order():
    assert _decode(FLOAT, struct.pack("<f", 1.5)) == 1.5


def _scraper(found: list) -> ZScraper:
    scraper = object.__new__(ZScraper)
    scraper._elf_inspector = MagicMock(types=TYPES, type_size=_size)
    scraper._elf_inspector.globals_named.return_value = found
    scraper._m_scraper = MagicMock()
    scraper._m_scraper.direct = scraper._m_scraper
    scraper._m_scraper.read_bytes.return_value = b"\x02"
    scraper._endianess = "little"
    return scraper


def test_two_statics_sharing_a_name_are_refused_with_where_each_is():
    statics = [(0x100, MODE, ("app/a.c", 3)), (0x200, MODE, ("app/b.c", 9))]

    with pytest.raises(SymbolError, match="app/a.c:3, app/b.c:9. Ask for FILE:NAME"):
        _scraper(statics).read_symbol("mode", 4096)
    assert _scraper(statics).read_symbol("b.c:mode", 4096)["address"] == 0x200


def test_a_symbol_past_the_limit_is_refused_before_any_read():
    scraper = _scraper([(0x100, GRID, ("app/a.c", 3))])

    with pytest.raises(SymbolError, match="4 bytes, over the 2-byte limit"):
        scraper.read_symbol("grid", 2)
    scraper._m_scraper.read_bytes.assert_not_called()


def test_a_type_outside_the_graph_is_refused_by_name():
    with pytest.raises(SymbolError, match="cannot decode"):
        _decode(999, b"\0")
    assert type_name(TYPES, GRID) == "int8_t[2][2]"
