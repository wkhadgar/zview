# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""``k_heap`` as a reader sees it."""

from zview.backend.base import HeapInfo
from zview.kinds.kind import FieldDoc, Kind, State, Unit, level, object_fields, waiters_text


def chunk_runs(chunks: list[dict]) -> list[list]:
    """
    A chunk map as ``[used, size, count]`` runs in address order: ``count``
    neighbouring chunks alike in use and size.
    """
    runs: list[list] = []
    for chunk in chunks:
        if runs and runs[-1][0] == chunk["used"] and runs[-1][1] == chunk["size"]:
            runs[-1][2] += 1
        else:
            runs.append([chunk["used"], chunk["size"], 1])
    return runs


class Heaps(Kind):
    key = "heaps"
    label = "HEP"
    title = "All Heaps"
    # A heap with nothing free blocks the next allocation.
    pressure = "exhausted"
    info = HeapInfo
    fields = {
        **object_fields("k_heap"),
        "location.address": FieldDoc("Where its z_heap is in target memory.", Unit.ADDRESS),
        "free_bytes": FieldDoc("Free bytes, chunk headers left out.", Unit.BYTES),
        "allocated_bytes": FieldDoc("Allocated bytes, chunk headers left out.", Unit.BYTES),
        "max_allocated_bytes": FieldDoc(
            "The highest allocated_bytes has ever been. It is kept between polls.", Unit.BYTES
        ),
        "usage_percent": FieldDoc(
            "allocated_bytes over free_bytes plus allocated_bytes. That total shrinks as the "
            "heap splits into more chunks, each with a header.",
            Unit.PERCENT,
        ),
        "chunks": FieldDoc(
            "The chunk map in address order as [used, size, count] runs of neighbouring "
            "chunks alike, each size in bytes with its header. Null unless the heap is read "
            "in full.",
            json_type="list[list] | None",
        ),
    }

    def to_json(self, info: HeapInfo) -> dict:
        """The info as every kind writes it, with its chunk map folded into runs."""
        row = super().to_json(info)
        if row["chunks"]:
            row["chunks"] = chunk_runs(row["chunks"])
        return row

    def state(self, info: HeapInfo) -> State:
        return State(
            info.usage_percent,
            f"{info.allocated_bytes}/{info.total_bytes}B",
            level(is_blocked=info.is_exhausted, is_busy=bool(info.waiters)),
        )

    def dump(self, info: HeapInfo) -> str:
        return (
            f"heap {info.name:20s} free={info.free_bytes} "
            f"alloc={info.allocated_bytes} watermark={info.max_allocated_bytes} "
            f"waiters={waiters_text(info.waiters)}"
        )
