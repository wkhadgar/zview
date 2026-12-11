# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""``k_timer`` as a reader sees it."""

from zview.backend.base import TimerInfo
from zview.kinds.kind import (
    FieldDoc,
    Kind,
    State,
    Unit,
    level,
    location_fields,
    object_fields,
    waiters_text,
)


def _caption(info: TimerInfo) -> str:
    """
    Stopped, or how often it expires. A timer without a callback is read by
    polling its status, so its unread expiries follow. First match wins.
    """
    period = next(
        text
        for applies, text in (
            (not info.is_running, "stopped"),
            (info.is_oneshot, "oneshot"),
            (True, f"every {info.period_ticks}t"),
        )
        if applies
    )
    if info.is_running and info.expiry_fn is None and info.status:
        return f"{period}, {info.status} unread"
    return period


class Timers(Kind):
    key = "timers"
    label = "TMR"
    title = "All Timers"
    info = TimerInfo
    fields = {
        **object_fields("k_timer"),
        "is_running": FieldDoc("Its timeout is queued: it will expire."),
        "period_ticks": FieldDoc(
            "Its period in kernel ticks (CONFIG_SYS_CLOCK_TICKS_PER_SEC), 0 for a one-shot.",
            Unit.TICKS,
        ),
        "status": FieldDoc(
            "Expiries since the last k_timer_status_get or sync. k_timer_start resets it, and "
            "it is 0 while a thread waits on the timer.",
            Unit.COUNT,
        ),
        **location_fields("expiry_fn", "the function it runs in ISR context on expiry", "defined"),
        **location_fields("stop_fn", "the function k_timer_stop runs", "defined"),
        "waiters": FieldDoc(
            "The thread waiting in k_timer_status_sync, if any. Null where the build's wait "
            "queue layout cannot be walked."
        ),
    }

    def state(self, info: TimerInfo) -> State:
        return State(
            100.0 if info.is_running else 0.0,
            _caption(info),
            level(is_busy=bool(info.waiters)),
        )

    def dump(self, info: TimerInfo) -> str:
        running = "running" if info.is_running else "stopped"
        period = "oneshot" if info.is_oneshot else f"every {info.period_ticks}t"
        expiry = (info.expiry_fn and info.expiry_fn.symbol) or "-"
        return (
            f"tmr  {info.name:20s} {running} {period} status={info.status} "
            f"expiry={expiry} waiters={waiters_text(info.waiters)}"
        )
