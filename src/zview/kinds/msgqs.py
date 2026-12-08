# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""``k_msgq`` as a reader sees it."""

from zview.backend.base import MsgqInfo
from zview.kinds.kind import FieldDoc, Kind, State, Unit, level, object_fields, waiters_text


class Msgqs(Kind):
    key = "msgqs"
    label = "MSG"
    title = "All Queues"
    info = MsgqInfo
    fields = {
        **object_fields("k_msgq"),
        "used_msgs": FieldDoc("The messages waiting in it.", Unit.COUNT),
        "max_msgs": FieldDoc("The messages it can hold.", Unit.COUNT),
        "msg_size": FieldDoc("Each message's size.", Unit.BYTES),
        "waiters": FieldDoc(
            "The threads queued on it, senders on a full queue or receivers on an empty one, in "
            "queue order. Null where the build's wait queue layout cannot be walked."
        ),
    }

    def state(self, info: MsgqInfo) -> State:
        # A full queue blocks its senders.
        return State(
            info.fill_percent,
            f"{info.used_msgs}/{info.max_msgs} × {info.msg_size}B",
            level(is_blocked=info.is_full, is_busy=bool(info.waiters)),
        )

    def dump(self, info: MsgqInfo) -> str:
        return (
            f"msgq {info.name:20s} {info.used_msgs}/{info.max_msgs} x {info.msg_size}B "
            f"waiters={waiters_text(info.waiters)}"
        )
