# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""A global variable's bytes decoded from its DWARF type."""

import math
import struct
from collections.abc import Callable

_CHARS = ("signed_char", "unsigned_char")
_FLOATS = {4: "f", 8: "d"}


class SymbolError(ValueError):
    """A symbol this decoder cannot read: unknown, ambiguous, too large or of an unknown type."""


def _scalar(types: dict, offset: int) -> tuple | None:
    """The scalar entry ``offset`` names, through any aliases, or None."""
    entry = types.get(offset)
    while entry is not None and entry[0] == "alias":
        entry = types.get(entry[1])
    return entry if entry is not None and entry[0] == "scalar" else None


def type_name(types: dict, offset: int) -> str:
    """The type at ``offset`` as C names it, such as ``struct k_timer`` or ``uint32_t[4]``."""
    match types.get(offset):
        case ("alias", target, name):
            return name or type_name(types, target)
        case ("scalar", _, kind, name, _):
            return name or kind
        case ("struct", name, _, _, is_union):
            return f"{'union' if is_union else 'struct'} {name or '(anonymous)'}"
        case ("array", element, dimensions):
            return type_name(types, element) + "".join(f"[{n}]" for n in dimensions)
    return "(unknown)"


def decode(
    types: dict, size_of: Callable[[int], int], offset: int, data: bytes, little: bool
) -> object:
    """
    ``data`` as the type at ``offset``: an int, float or bool for a base type,
    ``{"value", "name"}`` for an enum, an address for a pointer, a dict for a
    struct or union, a list for an array, and text for a char array.
    """
    order = "little" if little else "big"
    match types.get(offset):
        case ("alias", target, _):
            return decode(types, size_of, target, data, little)
        case ("scalar", size, kind, _, enumerators):
            return _decode_scalar(data[:size], kind, enumerators, order)
        case ("struct", _, _, members, _):
            fields: dict = {}
            for name, at, member_type, bits, bit_at in members:
                if bits is None:
                    value = decode(types, size_of, member_type, data[at:], little)
                else:
                    value = _bitfield(types, member_type, data, bits, bit_at, order)
                if name is None and isinstance(value, dict):
                    fields.update(value)
                else:
                    fields[name or f"anonymous_{len(fields)}"] = value
            return fields
        case ("array", element, dimensions):
            return _decode_array(types, size_of, element, dimensions, data, little)
    raise SymbolError(f"zview cannot decode {type_name(types, offset)}.")


def _decode_scalar(data: bytes, kind: str, enumerators: tuple, order: str) -> object:
    if kind == "float":
        if len(data) not in _FLOATS:
            raise SymbolError(f"zview cannot decode a {len(data)}-byte float.")
        return struct.unpack(("<" if order == "little" else ">") + _FLOATS[len(data)], data)[0]
    is_signed = kind in ("signed", "signed_char") or (
        kind == "enum" and any(value < 0 for value, _ in enumerators)
    )
    value = int.from_bytes(data, order, signed=is_signed)
    if kind == "bool":
        return bool(value)
    if kind == "enum":
        return {"value": value, "name": dict(enumerators).get(value)}
    return value


def _bitfield(types: dict, member_type: int, data: bytes, bits: int, bit_at: int, order: str):
    """A bitfield's value, its sign from its type. Bit positions count from the struct's start."""
    first, shift = divmod(bit_at, 8)
    raw = int.from_bytes(data[first : first + (shift + bits + 7) // 8], "little") >> shift
    raw &= (1 << bits) - 1
    scalar = _scalar(types, member_type)
    kind = scalar[2] if scalar is not None else "unsigned"
    if kind in ("signed", "signed_char") and raw >> (bits - 1):
        raw -= 1 << bits
    if kind == "enum":
        return {"value": raw, "name": dict(scalar[4]).get(raw)}
    return bool(raw) if kind == "bool" else raw


def _decode_array(types: dict, size_of, element: int, dimensions: tuple, data: bytes, little):
    stride = size_of(element) * math.prod(dimensions[1:])
    scalar = _scalar(types, element)
    if len(dimensions) == 1 and scalar is not None and scalar[2] in _CHARS and scalar[1] == 1:
        return data[: dimensions[0]].split(b"\0", 1)[0].decode(errors="replace")
    if len(dimensions) == 1:
        return [
            decode(types, size_of, element, data[i * stride :], little)
            for i in range(dimensions[0])
        ]
    return [
        _decode_array(types, size_of, element, dimensions[1:], data[i * stride :], little)
        for i in range(dimensions[0])
    ]
