# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""
ElfInspector performs a sweep of an ELF+DWARF file, extracting
symbol addresses, sizes, struct layouts, and variable-to-struct mappings into
plain Python dicts. The result is cached to disk so that subsequent sessions
on the same unmodified ELF skip the scan entirely.
"""

import bisect
import functools
import hashlib
import hmac
import io
import itertools
import marshal
import math
import os
import sys
from pathlib import Path
from typing import Literal

from elftools.dwarf.callframe import FDE, RegisterRule
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from zview.backend.base import Location

# HMAC key derived from the user's home directory: machine-specific, makes
# tampered cache files detectable across machines.
_CACHE_HMAC_KEY = hashlib.sha256(str(Path.home()).encode()).digest()
_HMAC_SIZE = 32  # SHA-256 digest length in bytes

_CACHE_SCHEMA_VERSION = 13

# A CFI rule: (CFA register, CFA offset, ((register, offset from the CFA), ...)).
Rule = tuple[int, int, tuple[tuple[int, int], ...]]

# The CFI register rules that zview follows: saved at an offset from the CFA, unchanged, or unknown.
_FOLLOWABLE_RULES = frozenset(
    {RegisterRule.OFFSET, RegisterRule.SAME_VALUE, RegisterRule.UNDEFINED}
)

# DWARF location opcodes: an object's own address, and the frame and register
# forms a function local takes.
_DW_OP_ADDR = 0x03
_DW_OP_FBREG = 0x91
_DW_OP_REGISTER_RANGE = range(0x50, 0x90)

# Structs found wherever a global holds them: as the variable itself, as an
# array element, or as a member of another object.
_NESTED_STRUCTS = ("k_thread",)

# Tags that only name or qualify the type they point to.
_ALIAS_TAGS = ("DW_TAG_typedef", "DW_TAG_const_type", "DW_TAG_volatile_type", "DW_TAG_atomic_type")

# Tags of a type that holds no members.
_SCALAR_TAGS = ("DW_TAG_base_type", "DW_TAG_enumeration_type", "DW_TAG_pointer_type")

# DW_AT_encoding of a base type, as the kind it decodes as.
_ENCODINGS = {
    0x2: "bool",  # DW_ATE_boolean
    0x4: "float",  # DW_ATE_float
    0x5: "signed",  # DW_ATE_signed
    0x6: "signed_char",  # DW_ATE_signed_char
    0x7: "unsigned",  # DW_ATE_unsigned
    0x8: "unsigned_char",  # DW_ATE_unsigned_char
}


class _TypeGraph:
    """The struct, union, array, alias and scalar types of a DWARF scan, by DIE offset."""

    def __init__(self) -> None:
        # ("struct", name, size, ((member, offset, type, bit size, bit position), ...),
        # is a union), ("array", element type, dimensions), ("alias", target
        # type, typedef name) or ("scalar", size, kind, name, ((value, enumerator), ...)).
        # A member's bit size and position, from the struct's start, are None
        # unless it is a bitfield. A scalar's kind is signed, unsigned,
        # signed_char, unsigned_char, float, bool, enum or pointer.
        self.types: dict[int, tuple] = {}
        self._placements: dict[tuple[int, str], tuple[tuple[str, int], ...]] = {}

    def size(self, offset: int) -> int:
        """Byte size of the type at ``offset``, 0 when it was not recorded."""
        match self.types.get(offset):
            case ("struct", _, size, *_) | ("scalar", size, *_):
                return size
            case ("array", element, dimensions):
                return math.prod(dimensions) * self.size(element)
            case ("alias", target, _):
                return self.size(target)
        return 0

    def placements(self, offset: int, struct_name: str) -> tuple[tuple[str, int], ...]:
        """``(path, byte offset)`` of each ``struct_name`` the type at ``offset`` holds by value."""
        key = (offset, struct_name)
        if key not in self._placements:
            # Set before the walk, so a type that loops back to itself ends it.
            self._placements[key] = ()
            self._placements[key] = tuple(self._walk(offset, struct_name))
        return self._placements[key]

    def _walk(self, offset: int, struct_name: str):
        match self.types.get(offset):
            case ("struct", name, *_) if name == struct_name:
                yield "", 0
            case ("struct", _, _, members, _):
                for member, member_offset, member_type, *_ in members:
                    prefix = f".{member}" if member else ""
                    for path, inner in self.placements(member_type, struct_name):
                        yield prefix + path, member_offset + inner
            case ("array", element, dimensions):
                held = self.placements(element, struct_name)
                if not held:
                    return
                stride = self.size(element)
                for position, index in enumerate(itertools.product(*map(range, dimensions))):
                    label = "".join(f"[{i}]" for i in index)
                    for path, inner in held:
                        yield label + path, position * stride + inner
            case ("alias", target, _):
                yield from self.placements(target, struct_name)


def _containing(
    spans: tuple[list[int], list[tuple[int, int, str]]], address: int
) -> tuple[str, int] | None:
    """The span that holds ``address``: its name and its start, else ``None``."""
    starts, sized = spans
    index = bisect.bisect_right(starts, address) - 1
    if index < 0:
        return None
    start, size, name = sized[index]
    return (name, start) if address < start + size else None


class ElfInspector:
    """
    Parses an ELF+DWARF file and exposes symbol and struct metadata.

    On first use, performs a single scan and persists the result to a
    cache directory. On subsequent uses with the same unmodified ELF,
    the cache is loaded directly, skipping the scan entirely.
    """

    def __init__(self, elf_path: str):
        self._path = Path(elf_path).resolve()
        if not self._path.exists():
            raise FileNotFoundError(f"ELF file not found at '{self._path}'")

        self._cache_dir = self._resolve_os_cache_dir()
        self._cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

        path_hash = hashlib.md5(str(self._path).encode()).hexdigest()
        self._cache_file = self._cache_dir / f"{path_hash}.bin"

        # Clean up any stale temp file left by a previously crashed write.
        self._cache_file.with_suffix(".tmp").unlink(missing_ok=True)

        self._symbols_address: dict[str, list[int]] = {}
        self._symbols_size: dict[str, list[int]] = {}
        self._symbols_is_object: dict[str, list[bool]] = {}
        self._symbols_is_code: dict[str, list[bool]] = {}
        self._struct_sizes: dict[str, int] = {}
        self._struct_members: dict[str, dict[str, int]] = {}
        self._struct_member_sizes: dict[str, dict[str, int]] = {}
        self._struct_variables: dict[str, list[str]] = {}
        self._struct_addresses: dict[str, dict[str, list[int]]] = {}
        self._struct_declarations: dict[str, list[str]] = {}
        self._nested_instances: dict[str, dict[str, list[int]]] = {}
        self._decl_sites: dict[int, tuple[int, int, int]] = {}
        self._function_sites: dict[int, tuple[int, int, int]] = {}
        # The line table, sorted by address. Each row's site applies up to the
        # next row's address, and a None site ends a run of code.
        self._line_addresses: list[int] = []
        self._line_sites: list[tuple[int, int, int] | None] = []
        # The CFI rules, sorted by address and stored like the line table.
        # A None rule marks code that zview cannot unwind.
        self._unwind_addresses: list[int] = []
        self._unwind_rules: list[Rule | None] = []
        self._resolved_files: dict[tuple[int, int], str] = {}
        # The type graph by DIE offset, and each global's (address, type, site).
        self._types: dict[int, tuple] = {}
        self._globals: dict[str, list[tuple[int, int, tuple[int, int, int] | None]]] = {}
        self._elfclass = 0
        self._is_little_endian = True
        self._cpu_arch: int | None = None

        if not self._load_cache():
            print("Loading ELF. This may take a while...", end="", flush=True, file=sys.stderr)
            try:
                self._perform_single_pass_scan()
                self._save_cache()
            except Exception:
                print(" failed.", file=sys.stderr)
                raise

            print(" OK.", file=sys.stderr)
        else:
            print(f"Loaded cached ELF @ {self._cache_file}", file=sys.stderr)

    @staticmethod
    def _resolve_os_cache_dir() -> Path:
        """Returns the OS-appropriate cache directory."""
        if sys.platform == "win32":
            return Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "zview"
        elif sys.platform == "darwin":
            return Path.home() / "Library" / "Caches" / "zview"
        else:
            return Path.home() / ".cache" / "zview"

    def _get_validation_metadata(self) -> tuple[float, int, int]:
        """
        Returns metadata used to validate the on-disk cache.

        The tuple (mtime, file size, sys.hexversion) uniquely identifies a
        particular build of a particular ELF on a particular Python version.
        Any change to the ELF or the interpreter invalidates the cache.
        """
        stats = self._path.stat()
        return (stats.st_mtime, stats.st_size, sys.hexversion, _CACHE_SCHEMA_VERSION)

    def _load_cache(self) -> bool:
        """
        Attempts to load and validate the on-disk cache.

        Returns True if the cache was valid and all internal dicts were
        restored, False if the cache is missing, stale, corrupted, or tampered.

        Security: the raw bytes are HMAC-SHA256 verified before marshal.load()
        is called. A maliciously crafted cache file will fail the signature
        check and be rejected without ever touching deserialization.
        """
        if not self._cache_file.exists():
            return False

        current_metadata = self._get_validation_metadata()

        try:
            raw = self._cache_file.read_bytes()

            if len(raw) < _HMAC_SIZE:
                return False

            stored_sig = raw[:_HMAC_SIZE]
            payload = raw[_HMAC_SIZE:]

            expected_sig = hmac.new(_CACHE_HMAC_KEY, payload, hashlib.sha256).digest()
            if not hmac.compare_digest(stored_sig, expected_sig):
                # Payload has been tampered with or belongs to a different machine.
                return False

            buf = io.BytesIO(payload)

            # nosec - marshal payload is HMAC-SHA256 verified above.
            cached_metadata = marshal.load(buf)
            if cached_metadata != current_metadata:
                return False

            # nosec - marshal payload is HMAC-SHA256 verified above.
            data = marshal.load(buf)

            self._is_little_endian = data["elf_le"]
            self._elfclass = data["elf_class"]
            self._symbols_address = data["sym_addr"]
            self._symbols_size = data["sym_size"]
            self._symbols_is_object = data["sym_is_obj"]
            self._symbols_is_code = data["sym_is_code"]
            self._struct_sizes = data["struct_sizes"]
            self._struct_members = data["struct_members"]
            self._struct_member_sizes = data["struct_member_sizes"]
            self._struct_variables = data["struct_vars"]
            self._struct_addresses = data["struct_addrs"]
            self._struct_declarations = data["struct_decls"]
            self._nested_instances = data["nested"]
            self._decl_sites = data["decl_sites"]
            self._function_sites = data["function_sites"]
            self._line_addresses = data["line_addresses"]
            self._line_sites = data["line_sites"]
            self._unwind_addresses = data["unwind_addresses"]
            self._unwind_rules = data["unwind_rules"]
            self._types = data["types"]
            self._globals = data["globals"]
            self._cpu_arch = data["cpu_arch"]
            return True

        except (EOFError, ValueError, TypeError, KeyError, OSError):
            return False

    def _save_cache(self):
        """
        Persists the parsed ELF data to disk as an HMAC-signed marshal payload.

        Write is atomic: payload is assembled in memory, prefixed with its
        HMAC-SHA256 signature, written to a .tmp file, then renamed into place.
        On POSIX, rename is atomic. On Windows, Path.replace() is the closest
        equivalent. A crash at any point leaves no corrupt cache file behind.
        """
        metadata = self._get_validation_metadata()
        data = {
            "elf_le": self._is_little_endian,
            "elf_class": self._elfclass,
            "sym_addr": self._symbols_address,
            "sym_size": self._symbols_size,
            "sym_is_obj": self._symbols_is_object,
            "sym_is_code": self._symbols_is_code,
            "struct_sizes": self._struct_sizes,
            "struct_members": self._struct_members,
            "struct_member_sizes": self._struct_member_sizes,
            "struct_vars": self._struct_variables,
            "struct_addrs": self._struct_addresses,
            "struct_decls": self._struct_declarations,
            "nested": self._nested_instances,
            "decl_sites": self._decl_sites,
            "function_sites": self._function_sites,
            "line_addresses": self._line_addresses,
            "line_sites": self._line_sites,
            "unwind_addresses": self._unwind_addresses,
            "unwind_rules": self._unwind_rules,
            "types": self._types,
            "globals": self._globals,
            "cpu_arch": self._cpu_arch,
        }

        tmp = self._cache_file.with_suffix(".tmp")
        try:
            buf = io.BytesIO()
            marshal.dump(metadata, buf)
            marshal.dump(data, buf)
            payload = buf.getvalue()

            sig = hmac.new(_CACHE_HMAC_KEY, payload, hashlib.sha256).digest()

            with open(tmp, "wb") as f:
                f.write(sig)
                f.write(payload)

            tmp.replace(self._cache_file)

        except OSError:
            tmp.unlink(missing_ok=True)

    def _collect_members(
        self,
        parent_die,
        struct_name: str,
        base_offset: int,
        member_types: dict[tuple[str, str], int],
    ) -> None:
        """Walk ``parent_die`` recording each ``DW_TAG_member``, and its type in ``member_types``.

        Anonymous members whose type is itself a struct or union are flattened:
        their inner members are folded into ``struct_name`` at the parent's
        offset. This is what makes ``_thread_base.prio`` resolvable when ``prio``
        sits inside an anonymous union+struct in Zephyr's headers.
        """
        for child in parent_die.iter_children():
            if child.tag != "DW_TAG_member":
                continue
            full_loc = base_offset + self._member_location(child)

            m_name_attr = child.attributes.get("DW_AT_name")
            if m_name_attr:
                m_name = m_name_attr.value.decode(errors="ignore")
                self._struct_members[struct_name][m_name] = full_loc
                if "DW_AT_type" in child.attributes:
                    type_offset = child.attributes["DW_AT_type"].value + child.cu.cu_offset
                    member_types[(struct_name, m_name)] = type_offset
                continue

            # Anonymous member: descend into its type if it's a struct/union.
            if "DW_AT_type" not in child.attributes:
                continue
            try:
                type_die = child.get_DIE_from_attribute("DW_AT_type")
            except Exception:
                continue
            if type_die.tag in ("DW_TAG_structure_type", "DW_TAG_union_type"):
                self._collect_members(type_die, struct_name, full_loc, member_types)

    @staticmethod
    def _member_location(member) -> int:
        """A ``DW_TAG_member``'s byte offset in its struct or union."""
        loc_attr = member.attributes.get("DW_AT_data_member_location")
        if loc_attr is None:
            # Union members elide the location attribute (offset is 0).
            return 0
        if loc_attr.form != "DW_FORM_exprloc":
            return loc_attr.value

        # DW_OP_plus_uconst, then the offset as a ULEB128.
        offset = 0
        for shift, byte in enumerate(loc_attr.value[1:]):
            offset |= (byte & 0x7F) << (7 * shift)
            if not byte & 0x80:
                break
        return offset

    def _aggregate_type(self, die, cu_offset: int) -> tuple:
        """A struct or union as its type graph entry."""
        name_attr = die.attributes.get("DW_AT_name")
        size_attr = die.attributes.get("DW_AT_byte_size")
        members = tuple(
            (
                child.attributes["DW_AT_name"].value.decode(errors="ignore")
                if "DW_AT_name" in child.attributes
                else None,
                self._member_location(child),
                child.attributes["DW_AT_type"].value + cu_offset,
                *self._bitfield(child),
            )
            for child in die.iter_children()
            if child.tag == "DW_TAG_member" and "DW_AT_type" in child.attributes
        )
        return (
            "struct",
            name_attr.value.decode(errors="ignore") if name_attr else None,
            size_attr.value if size_attr else 0,
            members,
            die.tag == "DW_TAG_union_type",
        )

    def _bitfield(self, member) -> tuple[int | None, int | None]:
        """
        A member's bit size and its bit position from the struct's start, both
        None unless it is a bitfield. DWARF 2 and 3 count the position from the
        storage unit's most significant bit, which is read here as little endian.
        """
        size_attr = member.attributes.get("DW_AT_bit_size")
        if size_attr is None:
            return None, None
        bits = size_attr.value
        if (data_bit := member.attributes.get("DW_AT_data_bit_offset")) is not None:
            return bits, data_bit.value
        storage = member.attributes["DW_AT_byte_size"].value * 8
        from_msb = member.attributes["DW_AT_bit_offset"].value
        return bits, self._member_location(member) * 8 + storage - from_msb - bits

    @staticmethod
    def _scalar_type(die, address_size: int) -> tuple | None:
        """A base type, an enum or a pointer as its type graph entry, None without a size."""
        size_attr = die.attributes.get("DW_AT_byte_size")
        if die.tag == "DW_TAG_pointer_type":
            return ("scalar", size_attr.value if size_attr else address_size, "pointer", None, ())
        if size_attr is None:
            return None
        name_attr = die.attributes.get("DW_AT_name")
        name = name_attr.value.decode(errors="ignore") if name_attr else None
        if die.tag == "DW_TAG_enumeration_type":
            enumerators = tuple(
                (
                    child.attributes["DW_AT_const_value"].value,
                    child.attributes["DW_AT_name"].value.decode(errors="ignore"),
                )
                for child in die.iter_children()
                if child.tag == "DW_TAG_enumerator"
            )
            return ("scalar", size_attr.value, "enum", name, enumerators)
        encoding = die.attributes.get("DW_AT_encoding")
        kind = _ENCODINGS.get(encoding.value if encoding else None, "unsigned")
        return ("scalar", size_attr.value, kind, name, ())

    @staticmethod
    def _array_type(die, cu_offset: int) -> tuple:
        """An array as its type graph entry. An unsized dimension holds nothing."""
        dimensions = []
        for subrange in die.iter_children():
            if subrange.tag != "DW_TAG_subrange_type":
                continue
            count = subrange.attributes.get("DW_AT_count")
            upper = subrange.attributes.get("DW_AT_upper_bound")
            if count is not None and isinstance(count.value, int):
                dimensions.append(count.value)
            # A zero-length array has its upper bound at -1, stored unsigned.
            elif upper is not None and isinstance(upper.value, int) and upper.value < 1 << 31:
                dimensions.append(upper.value + 1)
            else:
                dimensions.append(0)
        return ("array", die.attributes["DW_AT_type"].value + cu_offset, tuple(dimensions))

    def _variable_address(self, die, address_size: int) -> tuple[int | None, bool]:
        """
        ``(address, is static)`` from a variable DIE's ``DW_AT_location``.

        A frame or register location is not static. A location that is absent,
        at zero, or in a form this does not decode, is static with an unknown
        address.
        """
        location = die.attributes.get("DW_AT_location")
        if location is None or not isinstance(location.value, list) or not location.value:
            return None, True

        expression = bytes(location.value)
        opcode = expression[0]
        if opcode == _DW_OP_ADDR and len(expression) == 1 + address_size:
            order = "little" if self._is_little_endian else "big"
            # The linker leaves the location of an object it dropped at zero.
            return int.from_bytes(expression[1:], order) or None, True
        if opcode == _DW_OP_FBREG or opcode in _DW_OP_REGISTER_RANGE:
            return None, False

        return None, True

    @staticmethod
    def _declaration_site(die, cu_offset: int, declaration=None) -> tuple[int, int, int] | None:
        """
        ``(file index, line, CU offset)`` of a DIE's declaration, if it carries one.

        A definition leaves out the file or the line it shares with its
        ``declaration``, which then supplies it.
        """
        file_attr = die.attributes.get("DW_AT_decl_file")
        line_attr = die.attributes.get("DW_AT_decl_line")
        if declaration is not None:
            if file_attr is None:
                file_attr = declaration.attributes.get("DW_AT_decl_file")
                cu_offset = declaration.cu.cu_offset
            if line_attr is None:
                line_attr = declaration.attributes.get("DW_AT_decl_line")

        if file_attr is None or line_attr is None:
            return None
        return file_attr.value, line_attr.value, cu_offset

    def _perform_single_pass_scan(self):
        """
        Executes a sweep of the ELF and DWARF tree.

        Populates all internal dicts in a single pass with the `.symtab` and DWARF DIEs
        """
        with open(self._path, "rb") as file:
            elf = ELFFile(file)
            self._is_little_endian = elf.little_endian
            self._elfclass = elf.elfclass
            self._cpu_arch = self._m_profile_arch(elf)

            symtab = elf.get_section_by_name(".symtab")
            if symtab and isinstance(symtab, SymbolTableSection):
                for sym in symtab.iter_symbols():
                    name = sym.name
                    if not name:
                        continue
                    self._symbols_address.setdefault(name, []).append(sym.entry["st_value"])
                    self._symbols_size.setdefault(name, []).append(sym.entry["st_size"])
                    self._symbols_is_object.setdefault(name, []).append(
                        sym.entry["st_info"]["type"] == "STT_OBJECT"
                        and sym.entry["st_shndx"] not in ("SHN_UNDEF", "SHN_ABS")
                    )
                    self._symbols_is_code.setdefault(name, []).append(
                        sym.entry["st_info"]["type"] == "STT_FUNC"
                        and sym.entry["st_shndx"] not in ("SHN_UNDEF", "SHN_ABS")
                    )

            if not elf.has_dwarf_info():
                raise ValueError("ELF file lacks DWARF debug information.")

            dwarf = elf.get_dwarf_info()
            offset_to_struct: dict[int, str] = {}
            pending_vars: list[tuple[str, int, int | None, bool]] = []
            member_types: dict[tuple[str, str], int] = {}
            graph = _TypeGraph()
            line_rows: list[tuple[int, tuple[int, int, int] | None]] = []

            for CU in dwarf.iter_CUs():
                cu_offset = CU.cu_offset
                address_size = CU.header["address_size"]
                for die in CU.iter_DIEs():
                    if die.tag in ("DW_TAG_structure_type", "DW_TAG_union_type"):
                        if not die.attributes.get("DW_AT_declaration"):
                            graph.types[die.offset] = self._aggregate_type(die, cu_offset)
                    elif die.tag == "DW_TAG_array_type" and "DW_AT_type" in die.attributes:
                        graph.types[die.offset] = self._array_type(die, cu_offset)
                    elif die.tag in _ALIAS_TAGS and "DW_AT_type" in die.attributes:
                        target = die.attributes["DW_AT_type"].value + cu_offset
                        name_attr = die.attributes.get("DW_AT_name")
                        name = name_attr.value.decode(errors="ignore") if name_attr else None
                        graph.types[die.offset] = ("alias", target, name)
                    elif (
                        die.tag in _SCALAR_TAGS
                        and (scalar := self._scalar_type(die, address_size)) is not None
                    ):
                        graph.types[die.offset] = scalar

                    if die.tag == "DW_TAG_structure_type":
                        name_attr = die.attributes.get("DW_AT_name")
                        if not name_attr:
                            continue

                        struct_name = name_attr.value.decode(errors="ignore")
                        offset_to_struct[die.offset] = struct_name

                        if die.attributes.get("DW_AT_declaration"):
                            continue

                        size_attr = die.attributes.get("DW_AT_byte_size")
                        if size_attr:
                            self._struct_sizes[struct_name] = size_attr.value

                        self._struct_members.setdefault(struct_name, {})
                        self._collect_members(die, struct_name, 0, member_types)

                    elif die.tag == "DW_TAG_variable":
                        # The definition of an object declared extern keeps
                        # its address, and its name and type stay on the
                        # declaration it points to.
                        named = die
                        if (
                            "DW_AT_name" not in die.attributes
                            and "DW_AT_specification" in die.attributes
                        ):
                            named = die.get_DIE_from_attribute("DW_AT_specification")

                        name_attr = named.attributes.get("DW_AT_name")
                        type_attr = named.attributes.get("DW_AT_type")
                        if name_attr and type_attr:
                            var_name = name_attr.value.decode(errors="ignore")
                            # DWARF type references are relative to the CU start.
                            type_offset = type_attr.value + named.cu.cu_offset
                            address, is_static = self._variable_address(die, address_size)
                            pending_vars.append((var_name, type_offset, address, is_static))
                            if address is not None:
                                declaration = named if named is not die else None
                                site = self._declaration_site(die, cu_offset, declaration)
                                if site is not None:
                                    self._decl_sites[address] = site
                                found = self._globals.setdefault(var_name, [])
                                if all(at != address for at, _, _ in found):
                                    found.append((address, type_offset, site))

                    elif die.tag == "DW_TAG_subprogram":
                        low_pc = die.attributes.get("DW_AT_low_pc")
                        site = self._declaration_site(die, cu_offset)
                        # A function the linker dropped keeps a DIE at zero.
                        if low_pc and low_pc.value and site is not None:
                            # Thumb code pointers carry bit 0 set.
                            self._function_sites[low_pc.value & ~1] = site

                line_rows.extend(self._line_rows(dwarf, CU))

            # Rows at one address: the last one is what runs there.
            line_rows.sort(key=lambda row: row[0])
            by_address = dict(line_rows)
            self._line_addresses = list(by_address)
            self._line_sites = list(by_address.values())

            unwind_rows = self._unwind_rows(dwarf)
            # When one function ends where the next starts, the next one's rule wins.
            unwind_rows.sort(key=lambda row: (row[0], row[1] is not None))
            self._unwind_addresses = [address for address, _ in unwind_rows]
            self._unwind_rules = [rule for _, rule in unwind_rows]

            self._types = graph.types
            for (struct_name, member), type_offset in member_types.items():
                if size := graph.size(type_offset):
                    self._struct_member_sizes.setdefault(struct_name, {})[member] = size

            # Variable-to-struct resolution is deferred to a second loop over
            # pending_vars because DWARF type references may point forward in the
            # stream relative to the variable DIE's position.
            for var_name, type_offset, address, is_static in pending_vars:
                if address is not None:
                    for struct_name in _NESTED_STRUCTS:
                        instances = self._nested_instances.setdefault(struct_name, {})
                        for path, offset in graph.placements(type_offset, struct_name):
                            addresses = instances.setdefault(var_name + path, [])
                            if address + offset not in addresses:
                                addresses.append(address + offset)

                if type_offset in offset_to_struct:
                    struct_name = offset_to_struct[type_offset]
                    self._struct_variables.setdefault(struct_name, []).append(var_name)

                    if address is not None:
                        addresses = self._struct_addresses.setdefault(struct_name, {}).setdefault(
                            var_name, []
                        )
                        if address not in addresses:
                            addresses.append(address)
                    elif is_static:
                        self._struct_declarations.setdefault(struct_name, []).append(var_name)

    def get_symbol_info(self, symbol_name: str, info: Literal["address", "size"]) -> list[int]:
        """
        Returns the address or size list for a named ELF symbol.

        Raises LookupError if the symbol is not found.
        Raises ValueError for an unrecognized info type.
        """
        if info == "address":
            if symbol_name not in self._symbols_address:
                raise LookupError(f"Symbol '{symbol_name}' address not found.")
            return self._symbols_address[symbol_name]
        elif info == "size":
            if symbol_name not in self._symbols_size:
                raise LookupError(f"Symbol '{symbol_name}' size not found.")
            return self._symbols_size[symbol_name]
        else:
            raise ValueError(f"Invalid info type: {info}")

    def get_symbol_name_at(self, addr: int) -> str | None:
        """Reverse symbol lookup. Returns the symbol whose address matches ``addr``.

        Keys are stored with the Thumb bit cleared (Cortex-M function symbols
        carry an odd ``st_value`` which would otherwise miss every lookup).
        ARM mapping symbols (``$t``/``$a``/``$d``/``$x``) are skipped so they
        don't shadow real function symbols at the same address, and a sized
        symbol wins over a zero-size one such as a linker section marker.
        """
        cache = getattr(self, "_address_to_symbol", None)
        if cache is None:
            cache = {}
            entries = [
                (name, address, size)
                for name, addrs in self._symbols_address.items()
                if not name.startswith("$")
                for address, size in zip(addrs, self._symbols_size[name], strict=True)
            ]
            for is_sized in (True, False):
                for name, address, size in entries:
                    if bool(size) == is_sized:
                        cache.setdefault(address & ~1, name)
            self._address_to_symbol = cache
        return cache.get(addr & ~1)

    def get_struct_member_offset(self, struct_name: str, member_name: str) -> int:
        """
        Returns the byte offset of a named member within a named struct.

        Raises LookupError if the struct or member is not found in the DWARF info.
        """
        if struct_name not in self._struct_members:
            raise LookupError(f"Struct '{struct_name}' not found.")
        if member_name not in self._struct_members[struct_name]:
            raise LookupError(f"Member '{member_name}' not found in struct '{struct_name}'.")
        return self._struct_members[struct_name][member_name]

    def get_struct_member_size(self, struct_name: str, member_name: str) -> int:
        """
        Returns the byte size of a named member within a named struct.

        Raises LookupError if the member or the size of its type is not found.
        """
        try:
            return self._struct_member_sizes[struct_name][member_name]
        except KeyError as e:
            raise LookupError(f"Size of '{struct_name}.{member_name}' not found.") from e

    def get_struct_size(self, struct_name: str) -> int:
        """
        Returns the total byte size of a named struct.

        Raises LookupError if the struct is not found in the DWARF info.
        """
        if struct_name not in self._struct_sizes:
            raise LookupError(f"Size info for struct '{struct_name}' not found.")
        return self._struct_sizes[struct_name]

    def find_struct_variable_names(self, struct_name: str) -> list[str] | None:
        """
        Returns all global variable names whose type is the named struct,
        or None if no such variables were found in the DWARF info.

        The returned list is deduplicated (a symbol appearing in multiple
        compilation units is reported only once) and preserves DWARF
        discovery order. ZScraper's polling loop and recording/replay
        lockstep depend on this order being stable across processes.
        """
        if struct_name not in self._struct_variables:
            return None
        return list(dict.fromkeys(self._struct_variables[struct_name]))

    @property
    def cpu_arch(self) -> int | None:
        """The ARM ``Tag_CPU_arch`` of an M-profile ELF, else ``None``."""
        return self._cpu_arch

    @staticmethod
    def _m_profile_arch(elf: ELFFile) -> int | None:
        """``Tag_CPU_arch`` from ``elf``'s ARM attributes, when they name the M profile."""
        section = elf.get_section_by_name(".ARM.attributes")
        if section is None:
            return None

        tags = {
            attribute.tag: attribute.value
            for subsection in section.iter_subsections()
            for subsubsection in subsection.iter_subsubsections()
            for attribute in subsubsection.iter_attributes()
        }
        is_m_profile = tags.get("TAG_CPU_ARCH_PROFILE") == ord("M")
        return tags.get("TAG_CPU_ARCH") if is_m_profile else None

    @property
    def types(self) -> dict[int, tuple]:
        """The type graph by DIE offset, each entry as ``_TypeGraph`` describes it."""
        return self._types

    def type_size(self, offset: int) -> int:
        """Byte size of the type at ``offset``, 0 when it was not recorded."""
        graph = _TypeGraph()
        graph.types = self._types
        return graph.size(offset)

    def globals_named(self, name: str) -> list[tuple[int, int, tuple[str, int] | None]]:
        """Each global named ``name``: its address, its type's DIE offset and its site."""
        found = self._globals.get(name, [])
        return [(at, type_offset, self._resolve_site(site)) for at, type_offset, site in found]

    def decl_site(self, address: int) -> tuple[str, int] | None:
        """``(path, line)`` where the object at ``address`` is declared, if known."""
        return self._resolve_site(self._decl_sites.get(address))

    def function_site(self, address: int) -> tuple[str, int] | None:
        """``(path, line)`` where the function at ``address`` is defined, if known."""
        if not address:
            return None
        return self._resolve_site(self._function_sites.get(address & ~1))

    def object_location(self, address: int) -> Location:
        """The object at ``address``: its symbol and where it is declared, as far as known."""
        return Location(address, self.get_symbol_name_at(address), self.decl_site(address))

    def function_location(self, pointer: int) -> Location | None:
        """
        The function a code pointer calls, or ``None`` for a NULL one. The
        address is the pointer as read, its Thumb bit set.
        """
        if pointer == 0:
            return None
        return Location(pointer, self.get_symbol_name_at(pointer & ~1), self.function_site(pointer))

    def line_site(self, address: int) -> tuple[str, int] | None:
        """``(path, line)`` of the instruction at ``address``, if the line table covers it."""
        index = bisect.bisect_right(self._line_addresses, address & ~1) - 1
        if index < 0:
            return None
        return self._resolve_site(self._line_sites[index])

    def unwind_rule(self, address: int) -> Rule | None:
        """Return the CFI rule for the code at ``address``, or ``None`` if zview can't follow it."""
        index = bisect.bisect_right(self._unwind_addresses, address & ~1) - 1
        if index < 0:
            return None
        return self._unwind_rules[index]

    def enumerators(self, *enum_names: str) -> dict[int, str]:
        """Map each value of the named enums to its name. A later enum wins on a shared value."""
        names: dict[int, str] = {}
        for enum_name in enum_names:
            for entry in self._types.values():
                if entry[0] == "scalar" and entry[2] == "enum" and entry[3] == enum_name:
                    names.update(dict(entry[4]))
        return names

    def containing_function(self, address: int) -> tuple[str, int] | None:
        """The function whose code holds ``address``: its name and its start, else ``None``."""
        return _containing(self._function_spans, address & ~1)

    def holder(self, address: int) -> Location | None:
        """The sized function or object that holds ``address``, else ``None``."""
        function = self.containing_function(address)
        if function is not None:
            name, start = function
            return Location(address, name, None, (address & ~1) - start)
        held = _containing(self._object_spans, address)
        if held is None:
            return None
        name, start = held
        return Location(address, name, None, address - start)

    @functools.cached_property
    def _function_spans(self) -> tuple[list[int], list[tuple[int, int, str]]]:
        """Each sized function as (start, size, name), sorted, with the starts alone for bisect."""
        return self._spans(self._symbols_is_code, ~1)

    @functools.cached_property
    def _object_spans(self) -> tuple[list[int], list[tuple[int, int, str]]]:
        """Each sized object as (start, size, name), sorted, with the starts alone for bisect."""
        return self._spans(self._symbols_is_object, ~0)

    def _spans(
        self, kinds: dict[str, list[bool]], mask: int
    ) -> tuple[list[int], list[tuple[int, int, str]]]:
        """The sized symbols ``kinds`` marks, their starts masked with ``mask``."""
        spans = sorted(
            (start & mask, size, name)
            for name, starts in self._symbols_address.items()
            if not name.startswith("$")
            for start, size, is_kind in zip(
                starts, self._symbols_size[name], kinds.get(name, ()), strict=False
            )
            if size and is_kind
        )
        return [span[0] for span in spans], spans

    def locate(self, address: int) -> Location:
        """
        Locate any address on the target. In code, give the function that
        contains it and the line that runs there. Elsewhere, give only an
        object that starts at it.
        """
        return self._place(address, address)

    def locate_return(self, address: int) -> Location:
        """
        Locate a return address, such as an LR, by the call before it. A call
        to a function that never returns is the last instruction of its caller.
        """
        return self._place(address, (address & ~1) - 1)

    def _place(self, address: int, at: int) -> Location:
        """The Location of ``address``, with the function and line that contain ``at``."""
        function = self.containing_function(at)
        if function is None:
            return self.object_location(address)

        name, start = function
        return Location(address, name, self.line_site(at), (address & ~1) - start)

    @staticmethod
    def _line_rows(dwarf, cu) -> list[tuple[int, tuple[int, int, int] | None]]:
        """A CU's line table rows as ``(address, site)``, an end of a run of code as ``None``."""
        program = dwarf.line_program_for_CU(cu)
        if program is None:
            return []
        return [
            (
                entry.state.address & ~1,
                None
                if entry.state.end_sequence
                else (entry.state.file, entry.state.line, cu.cu_offset),
            )
            for entry in program.get_entries()
            if entry.state is not None
        ]

    @staticmethod
    def _unwind_rows(dwarf) -> list[tuple[int, tuple | None]]:
        """
        Read the ``.debug_frame`` rows as ``(address, rule)``. Each function's
        code ends with a ``None`` rule. A row also gets ``None`` when it uses a
        rule that zview cannot follow.
        """
        if not dwarf.has_CFI():
            return []
        rows = []
        for entry in dwarf.CFI_entries():
            if not isinstance(entry, FDE):
                continue
            start = entry.header["initial_location"] & ~1
            for row in entry.get_decoded().table:
                cfa = row["cfa"]
                saved = tuple(
                    (register, rule.arg)
                    for register, rule in row.items()
                    if isinstance(rule, RegisterRule) and rule.type == RegisterRule.OFFSET
                )
                is_followable = cfa.expr is None and all(
                    rule.type in _FOLLOWABLE_RULES
                    for rule in row.values()
                    if isinstance(rule, RegisterRule)
                )
                rows.append(
                    (row["pc"] & ~1, (cfa.reg, cfa.offset, saved) if is_followable else None)
                )
            rows.append((start + entry.header["address_range"], None))
        return rows

    def _resolve_site(self, site: tuple[int, int, int] | None) -> tuple[str, int] | None:
        """Turn a stored ``(file index, line, CU offset)`` into a path and a line."""
        if site is None:
            return None

        file_index, line, cu_offset = site
        key = (cu_offset, file_index)
        if key not in self._resolved_files:
            path = self._read_file_name(cu_offset, file_index)
            if path is None:
                return None
            self._resolved_files[key] = path

        return self._resolved_files[key], line

    def _read_file_name(self, cu_offset: int, file_index: int) -> str | None:
        """
        The path of a CU's file table entry, read from the ELF on demand.

        A line program at version 5 indexes its file table from zero, an older
        one from one, where directory zero is the compilation directory.
        """
        try:
            with open(self._path, "rb") as file:
                dwarf = ELFFile(file).get_dwarf_info()
                cu = next((c for c in dwarf.iter_CUs() if c.cu_offset == cu_offset), None)
                if cu is None:
                    return None

                header = dwarf.line_program_for_CU(cu).header
                version_5 = header["version"] >= 5
                entries = header["file_entry"]
                index = file_index - (0 if version_5 else 1)
                if not 0 <= index < len(entries):
                    return None

                entry = entries[index]
                name = entry.name.decode(errors="ignore")
                if name.startswith("/"):
                    return name

                directory = self._directory_name(cu, header, entry.dir_index, version_5)
                return f"{directory}/{name}" if directory else name
        except (OSError, KeyError, AttributeError, StopIteration):
            return None

    @staticmethod
    def _directory_name(cu, header, dir_index: int, is_version_5: bool) -> str | None:
        """The directory of a file table entry, by the indexing its version uses."""
        directories = header["include_directory"]
        if not is_version_5 and dir_index == 0:
            comp_dir = cu.get_top_DIE().attributes.get("DW_AT_comp_dir")
            return comp_dir.value.decode(errors="ignore") if comp_dir else None

        index = dir_index if is_version_5 else dir_index - 1
        if not 0 <= index < len(directories):
            return None

        entry = directories[index]
        raw = entry if isinstance(entry, bytes) else entry.name
        return raw.decode(errors="ignore")

    def find_struct_instances(self, struct_name: str) -> dict[str, list[int]]:
        """
        Map ``{name: addresses}`` for every global instance of the named struct.

        A variable's own DWARF location answers first, which separates
        same-named statics across translation units. A name known only through
        a declaration comes from the symbol table instead, where only a defined
        data symbol sized like the struct counts.
        A function local is not an instance. Order follows DWARF discovery.
        """
        located = self._struct_addresses.get(struct_name, {})
        declared = set(self._struct_declarations.get(struct_name, []))

        found: dict[str, list[int]] = {}
        for name in self.find_struct_variable_names(struct_name) or []:
            if name in located:
                found[name] = list(located[name])
            elif name in declared:
                addresses = self._object_symbols(name, struct_name)
                if addresses:
                    found[name] = addresses

        return found

    def find_nested_instances(self, struct_name: str) -> dict[str, list[int]]:
        """
        Map ``{path: addresses}`` for every instance of the named struct a global
        holds by value: the variable itself, an array element such as
        ``z_idle_threads[0]``, or a member such as ``k_sys_work_q.thread``.

        Only the structs in ``_NESTED_STRUCTS`` are indexed. Order follows DWARF
        discovery.
        """
        return {
            path: list(addresses)
            for path, addresses in self._nested_instances.get(struct_name, {}).items()
        }

    def _object_symbols(self, name: str, struct_name: str) -> list[int]:
        """Addresses of the defined data symbols named ``name`` sized like the struct."""
        if struct_name not in self._struct_sizes:
            return []
        struct_size = self._struct_sizes[struct_name]

        return [
            address
            for address, size, is_object in zip(
                self._symbols_address.get(name, []),
                self._symbols_size.get(name, []),
                self._symbols_is_object.get(name, []),
                strict=True,
            )
            if is_object and size in (0, struct_size)
        ]
