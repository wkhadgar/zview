# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""``k_heap`` as a reader sees it."""

from zview.backend.base import HeapInfo
from zview.kinds.kind import FieldDoc, Kind, State, Unit, level, object_fields, waiters_text


class Heaps(Kind):
    key = "heaps"
    label = "HEP"
    title = "All Heaps"
    # A heap with nothing free blocks the next allocation.
    pressure = "exhausted"
    info = HeapInfo
    fields = {
        **object_fields("k_heap"),
        "address": FieldDoc("Where its z_heap is in target memory.", Unit.ADDRESS),
        "free_bytes": FieldDoc("Free bytes, chunk headers left out.", Unit.BYTES),
        "allocated_bytes": FieldDoc("Allocated bytes, chunk headers left out.", Unit.BYTES),
        "max_allocated_bytes": FieldDoc(
            "The most allocated_bytes ever were, which holds between polls.", Unit.BYTES
        ),
        "usage_percent": FieldDoc(
            "allocated_bytes over free_bytes plus allocated_bytes. That total shrinks as the "
            "heap splits into more chunks, each with a header.",
            Unit.PERCENT,
        ),
        "chunks": FieldDoc(
            "The chunk map in address order, each chunk used or free with its size in bytes, "
            "its header included. Null unless the heap is read in full."
        ),
    }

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
