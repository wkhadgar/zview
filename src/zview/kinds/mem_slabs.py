# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""``k_mem_slab`` as a reader sees it."""

from zview.backend.base import MemSlabInfo
from zview.kinds.kind import FieldDoc, Kind, State, Unit, level, object_fields, waiters_text


class MemSlabs(Kind):
    key = "mem_slabs"
    label = "SLB"
    title = "All Slabs"
    # An exhausted slab blocks the next allocation.
    pressure = "exhausted"
    info = MemSlabInfo
    fields = {
        **object_fields("k_mem_slab"),
        "num_blocks": FieldDoc("The blocks it owns.", Unit.COUNT),
        "block_size": FieldDoc("Each block's size.", Unit.BYTES),
        "num_used": FieldDoc("The blocks handed out.", Unit.COUNT),
        "max_used": FieldDoc(
            "The most blocks ever handed out at once, which holds between polls. Null without "
            "CONFIG_MEM_SLAB_TRACE_MAX_UTILIZATION.",
            Unit.COUNT,
        ),
    }

    def state(self, info: MemSlabInfo) -> State:
        return State(
            info.fill_percent,
            f"{info.num_used}/{info.num_blocks} × {info.block_size}B",
            level(is_blocked=info.is_exhausted, is_busy=bool(info.waiters)),
        )

    def dump(self, info: MemSlabInfo) -> str:
        peak = "-" if info.max_used is None else info.max_used
        return (
            f"slab {info.name:20s} {info.num_used}/{info.num_blocks} x {info.block_size}B "
            f"watermark={peak} waiters={waiters_text(info.waiters)}"
        )
