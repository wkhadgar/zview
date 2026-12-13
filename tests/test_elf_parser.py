# Copyright (c) 2025 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from zview.backend.elf_inspector import ElfInspector


@pytest.fixture
def elf_path():
    base_dir = Path(__file__).parent
    return base_dir / "fixtures" / "zephyr.elf"


@pytest.fixture
def parser(elf_path):
    parser = ElfInspector(str(elf_path))
    yield parser


def test_symbol_address_lookup(parser):
    addr = parser.get_symbol_info("_kernel", "address")
    assert len(addr) == 1
    assert isinstance(addr[0], int)
    assert addr[0] > 0


def test_struct_member_offsets(parser):
    ts_offset = parser.get_struct_member_offset("k_thread", "base")
    assert ts_offset == 0

    val_offset = parser.get_struct_member_offset("k_thread", "init_data")
    assert val_offset == 100


def test_struct_member_sizes_follow_the_typedefs(parser):
    """uint16_t and int8_t resolve to their base types, inside an anonymous union too."""
    assert parser.get_struct_member_size("_thread_base", "user_options") == 2
    assert parser.get_struct_member_size("_thread_base", "prio") == 1


@pytest.mark.parametrize(("expression", "offset"), [([0x23, 0x7F], 127), ([0x23, 0x80, 0x02], 256)])
def test_an_expression_member_location_is_a_uleb128(expression, offset):
    """DWARF 2 and 3 place a member with DW_OP_plus_uconst."""
    location = SimpleNamespace(form="DW_FORM_exprloc", value=expression)
    member = SimpleNamespace(attributes={"DW_AT_data_member_location": location})

    assert ElfInspector._member_location(member) == offset


def test_struct_size(parser):
    size = parser.get_struct_size("k_thread")
    assert size == 192


def test_find_variable_by_struct_type(parser):
    vars_found = parser.find_struct_variable_names("k_thread")

    assert vars_found is not None
    assert "z_main_thread" in vars_found


def test_struct_not_found(parser):
    with pytest.raises(LookupError):
        parser.get_struct_size("k_struct")


def test_find_struct_variable_names_order_is_deterministic(elf_path):
    """Two fresh ``ElfInspector`` instances on the same ELF return identical order."""
    first = ElfInspector(str(elf_path)).find_struct_variable_names("k_thread")
    second = ElfInspector(str(elf_path)).find_struct_variable_names("k_thread")
    assert first is not None
    assert first == second


def _inspector(
    variables: list[str],
    located: dict[str, list[int]] | None = None,
    declarations: list[str] | None = None,
    symbols: dict[str, list[tuple[int, int, bool]]] | None = None,
) -> ElfInspector:
    """
    ``ElfInspector`` over hand-written DWARF and symbol data, with no ELF on disk.

    ``symbols`` maps a name to the ``(address, size, is a data object)`` row of
    each symbol table entry carrying it.
    """
    inspector = ElfInspector.__new__(ElfInspector)
    inspector._struct_sizes = {"k_sem": 16}
    inspector._struct_variables = {"k_sem": variables}
    inspector._struct_addresses = {"k_sem": located or {}}
    inspector._struct_declarations = {"k_sem": declarations or []}

    symbols = symbols or {}
    inspector._symbols_address = {n: [a for a, _, _ in rows] for n, rows in symbols.items()}
    inspector._symbols_size = {n: [s for _, s, _ in rows] for n, rows in symbols.items()}
    inspector._symbols_is_object = {n: [o for _, _, o in rows] for n, rows in symbols.items()}
    inspector._symbols_is_code = {n: [not o for _, _, o in rows] for n, rows in symbols.items()}
    return inspector


def test_a_same_named_pointer_is_not_an_instance():
    """Zephyr's Bluetooth controller has this pair, in ull.c and hci_driver.c."""
    inspector = _inspector(
        ["sem_recv"],
        located={"sem_recv": [0x20003110]},
        symbols={"sem_recv": [(0x20002D34, 4, True), (0x20003110, 16, True)]},
    )

    assert inspector.find_struct_instances("k_sem") == {"sem_recv": [0x20003110]}


def test_a_function_local_is_not_an_instance():
    """A local's location names a frame, so it has no address to read."""
    inspector = _inspector(["sync_sem"])

    assert inspector.find_struct_instances("k_sem") == {}


def test_a_name_known_only_by_declaration_comes_from_the_symbol_table():
    """A build that emits no definition for a declared name still lists it."""
    inspector = _inspector(
        ["sys_sem"],
        declarations=["sys_sem"],
        symbols={"sys_sem": [(0x20000100, 16, True)]},
    )

    assert inspector.find_struct_instances("k_sem") == {"sys_sem": [0x20000100]}


def test_a_declared_name_whose_symbol_is_the_wrong_size_is_not_an_instance():
    inspector = _inspector(
        ["sem_recv"],
        declarations=["sem_recv"],
        symbols={"sem_recv": [(0x20002D34, 4, True)]},
    )

    assert inspector.find_struct_instances("k_sem") == {}


def test_a_declared_name_that_is_not_a_data_symbol_is_not_an_instance():
    inspector = _inspector(
        ["sem"],
        declarations=["sem"],
        symbols={"sem": [(0x8001234, 16, False)]},
    )

    assert inspector.find_struct_instances("k_sem") == {}


def test_an_object_is_named_by_its_own_symbol_over_a_section_marker_at_its_address():
    inspector = _inspector(
        [],
        symbols={
            "_k_timer_list_start": [(0x20000100, 0, False)],
            "bench_oneshot": [(0x20000100, 56, True)],
        },
    )

    assert inspector.get_symbol_name_at(0x20000100) == "bench_oneshot"


def _located(symbols: dict[str, list[tuple[int, int, bool]]]) -> ElfInspector:
    inspector = _inspector([], symbols=symbols)
    inspector._line_addresses, inspector._line_sites, inspector._decl_sites = [], [], {}
    return inspector


def test_a_return_address_inside_a_function_is_told_from_its_start():
    """A Thumb function's symbol and an LR both carry bit 0 set."""
    inspector = _located({"tick_expiry": [(0x10000A2D, 0x40, False)]})

    location = inspector.locate(0x10000A49)

    assert (location.symbol, location.offset) == ("tick_expiry", 0x1C)


def test_a_return_address_past_its_caller_names_the_caller():
    """A call to a function that never returns ends its caller, so the LR is the next function."""
    inspector = _located(
        {
            "k_sys_fatal_error_handler": [(0x54EF, 0x6, False)],
            "z_heap_alloc_helper": [(0x54F5, 0x20, False)],
        }
    )

    location = inspector.locate_return(0x54F5)

    assert (location.address, location.symbol, location.offset) == (
        0x54F5,
        "k_sys_fatal_error_handler",
        0x6,
    )


def test_a_data_address_inside_an_object_names_no_object():
    """An overflow past a stack's bottom lands in the stack below, which did nothing."""
    inspector = _located({"bench_workq_stack": [(0x20005540, 0x300, True)]})

    assert inspector.locate(0x20005838).symbol is None


def test_a_located_instance_carries_its_dwarf_address(parser):
    assert parser.find_struct_instances("k_heap") == {
        "my_kernel_heap": parser.get_symbol_info("my_kernel_heap", "address")
    }


def test_an_object_declared_extern_resolves_through_its_definition(parser):
    """``z_main_thread``'s definition names nothing and points at its declaration."""
    instances = parser.find_struct_instances("k_thread")

    assert instances["z_main_thread"] == parser.get_symbol_info("z_main_thread", "address")


def test_an_object_declared_extern_carries_its_definition_site(parser):
    """The site is the definition's own line, not the header that declares it."""
    address = parser.get_symbol_info("z_main_thread", "address")[0]

    path, line = parser.decl_site(address)

    assert path.endswith("kernel/init.c")
    assert line == 56


def test_an_object_carries_the_site_it_is_declared_at(parser):
    address = parser.find_struct_instances("k_heap")["my_kernel_heap"][0]

    path, line = parser.decl_site(address)

    assert path.endswith("samples/basic/sys_heap/src/main.c")
    assert line == 21


def test_a_function_carries_the_site_it_is_defined_at(parser):
    """A Thumb pointer's low bit is not part of the address."""
    address = parser.get_symbol_info("main", "address")[0]

    assert parser.function_site(address) == parser.function_site(address | 1)
    path, line = parser.function_site(address)
    assert path.endswith("samples/basic/sys_heap/src/main.c")
    assert line == 83


def test_an_address_with_no_site_resolves_to_nothing(parser):
    """A function the linker dropped keeps a DIE at zero, which is not a site."""
    assert parser.decl_site(0x1) is None
    assert parser.decl_site(0) is None
    assert parser.function_site(0) is None
    assert parser.function_site(0x1) is None


def test_a_site_survives_the_cache(elf_path):
    """The sites ride in the cached scan, so a second session needs no rescan."""
    first = ElfInspector(str(elf_path))
    address = first.find_struct_instances("k_heap")["my_kernel_heap"][0]

    assert ElfInspector(str(elf_path)).decl_site(address) == first.decl_site(address)


def test_an_object_the_linker_dropped_is_not_an_instance(parser):
    """Its definition keeps a location at zero, and no symbol backs it."""
    assert "z_malloc_heap_mutex" in parser.find_struct_variable_names("sys_mutex")
    assert "z_malloc_heap_mutex" not in parser.find_struct_instances("sys_mutex")


@pytest.fixture
def extern_sites():
    """
    Host build with version 5 line tables, from three files:

    s.h:2  ``extern struct k_sem same_line_sem;``
    b.c:2  ``struct k_sem same_line_sem;``, the same line number as its declaration
    a.c:2  ``extern struct k_sem same_file_sem;``, then a.c:4 defines it
    a.c:6  ``main``
    """
    return ElfInspector(str(Path(__file__).parent / "fixtures" / "extern_sites.elf"))


def _site(inspector: ElfInspector, name: str) -> tuple[str, int]:
    address = inspector.find_struct_instances("k_sem")[name][0]
    path, line = inspector.decl_site(address)
    return path.rsplit("/", 1)[-1], line


def test_a_definition_in_its_declarations_file_takes_that_file(extern_sites):
    """GCC leaves the file off a definition that shares it with the declaration."""
    assert _site(extern_sites, "same_file_sem") == ("a.c", 4)


def test_a_definition_on_its_declarations_line_takes_that_line(extern_sites):
    """GCC leaves the line off a definition whose number matches the declaration's."""
    assert _site(extern_sites, "same_line_sem") == ("b.c", 2)


def test_a_version_5_line_table_resolves_a_function(extern_sites):
    path, line = extern_sites.function_site(extern_sites.get_symbol_info("main", "address")[0])

    assert (path, line) == ("/src/a.c", 6)


def test_every_thread_object_is_found_with_its_path(parser):
    """The array element is one ``find_struct_instances`` cannot see."""
    assert parser.find_nested_instances("k_thread") == {
        "_k_thread_obj_stress_id": [0x200000B8],
        "z_main_thread": [0x20000238],
        "z_idle_threads[0]": [0x20000178],
        "_thread_dummy": [0x20000338],
    }


def _graph(types: dict[int, tuple]):
    from zview.backend.elf_inspector import _TypeGraph

    graph = _TypeGraph()
    graph.types = types
    return graph


# A 128-byte thread, a work queue holding one at offset 16, and a typedef of it.
_THREAD, _QUEUE, _QUEUE_T = 1, 2, 3
_TYPES = {
    _THREAD: ("struct", "k_thread", 128, (), False),
    _QUEUE: (
        "struct",
        "k_work_q",
        160,
        (("queue", 0, 99, None, None), ("thread", 16, _THREAD, None, None)),
        False,
    ),
    _QUEUE_T: ("alias", _QUEUE, "k_work_q_t"),
}


def test_a_member_thread_sits_at_its_member_offset():
    assert _graph(_TYPES).placements(_QUEUE, "k_thread") == ((".thread", 16),)


def test_an_array_steps_by_its_element_size_through_a_typedef():
    graph = _graph({**_TYPES, 4: ("array", _QUEUE_T, (2,))})

    assert graph.placements(4, "k_thread") == (("[0].thread", 16), ("[1].thread", 176))


def test_a_two_dimensional_array_is_laid_out_row_by_row():
    graph = _graph({**_TYPES, 4: ("array", _THREAD, (2, 2))})

    assert graph.placements(4, "k_thread") == (
        ("[0][0]", 0),
        ("[0][1]", 128),
        ("[1][0]", 256),
        ("[1][1]", 384),
    )


def test_a_zero_length_array_and_an_unrecorded_type_hold_nothing():
    """A thread behind a pointer is not held: a pointer is a scalar."""
    graph = _graph({**_TYPES, 4: ("array", _THREAD, (0,))})

    assert graph.placements(4, "k_thread") == ()
    assert graph.placements(99, "k_thread") == ()


def test_a_type_that_loops_back_to_itself_ends_the_walk():
    graph = _graph({**_TYPES, 4: ("struct", "loop", 8, (("self", 0, 4, None, None),), False)})

    assert graph.placements(4, "k_thread") == ()
