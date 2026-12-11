# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

from zview.backend.base import Location, ThreadInfo
from zview.kernel.threads import Threads, _with_dead
from zview.kinds import BY_KEY

_DEAD = 1 << 3
_WORKER, _OTHER = 0x2000, 0x3000

_SESSION = MagicMock(layout=MagicMock(thread_usage=0x10, cpu_usage=0x20))


def _polled(address: int, cycles: int, watermark: int, state: int, priority: int) -> dict:
    info = ThreadInfo(Location(address), 0x8000, 512, f"t{address:X}", None)
    return {
        "info": info,
        "usage_delta": cycles,
        "is_active": cycles > 0,
        "watermark": watermark,
        "stack_usage_pct": watermark / 512 * 100,
        "meta": {"state": state, "priority": priority},
    }


def _frame(threads: Threads, *polled: dict) -> dict[int, ThreadInfo]:
    deltas = {p["info"].address: p["usage_delta"] for p in polled}
    return {t.address: t for t in threads._finalize(_SESSION, list(polled), deltas)}


def test_a_thread_that_ends_keeps_its_last_alive_row_with_no_share():
    threads = Threads()
    _frame(threads, _polled(_WORKER, 60, 300, 0, 5), _polled(_OTHER, 40, 100, 0, 7))

    row = _frame(threads, _polled(_WORKER, 0, 512, _DEAD, 9), _polled(_OTHER, 100, 100, 0, 7))

    dead = row[_WORKER]
    assert dead.is_dead and dead.state == _DEAD
    assert (dead.priority, dead.runtime.stack_watermark) == (5, 300)
    assert (dead.runtime.cpu, dead.runtime.cpu_normalized, dead.runtime.is_active) == (
        0.0,
        0.0,
        False,
    )
    assert row[_OTHER].runtime.cpu_normalized == 100.0


def test_a_reset_forgets_the_rows_read_alive():
    threads = Threads()
    _frame(threads, _polled(_WORKER, 60, 300, 0, 5))
    threads.reset()

    dead = _frame(threads, _polled(_WORKER, 0, 512, _DEAD, 9))[_WORKER]

    assert dead.is_dead
    assert (dead.priority, dead.runtime.stack_watermark) == (9, 512)


def test_discovery_adds_the_dead_static_threads_the_kernel_list_lost():
    listed = {
        "main": ThreadInfo(Location(0x1000), 0, 0, "main", None, state=0),
        "worker": ThreadInfo(Location(0x5000), 0, 0, "worker", None, state=0),
    }
    static = {
        "main": ThreadInfo(Location(0x1000), 0, 0, "main", None, state=0),
        "sleeper": ThreadInfo(Location(_OTHER), 0, 0, "sleeper", None, state=0),
        "worker": ThreadInfo(Location(_WORKER), 0, 0, "worker", None, state=_DEAD),
        "loader": ThreadInfo(Location(0x4000), 0, 0, "loader", None, state=_DEAD),
    }

    threads = _with_dead(listed, static, max_threads=4)

    assert {name: t.address for name, t in threads.items()} == {
        "main": 0x1000,
        "worker": 0x5000,
        f"worker @ 0x{_WORKER:X}": _WORKER,
        "loader": 0x4000,
    }
    assert len(_with_dead(listed, static, max_threads=3)) == 3


def test_a_dead_thread_reads_dead_at_a_glance_and_in_its_dump():
    info = ThreadInfo(Location(_WORKER), 0x8000, 512, "worker", None, state=_DEAD, is_dead=True)

    assert BY_KEY["threads"].state(info).text == "dead"
    assert BY_KEY["threads"].dump(info).endswith(" dead")
