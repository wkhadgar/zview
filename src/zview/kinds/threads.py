# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""Threads, which the thread views show rather than a table of objects."""

from zview.backend.base import ThreadInfo
from zview.kinds.kind import FieldDoc, Kind, State, Unit, level


class Threads(Kind):
    key = "threads"
    info = ThreadInfo
    fields = {
        "address": FieldDoc("Where the k_thread is in target memory.", Unit.ADDRESS),
        "stack_start": FieldDoc(
            "The lowest address of its stack. Null without CONFIG_THREAD_STACK_INFO.",
            Unit.ADDRESS,
        ),
        "stack_size": FieldDoc(
            "Its stack's size. Null without CONFIG_THREAD_STACK_INFO.", Unit.BYTES
        ),
        "name": FieldDoc(
            "Its name, or 'thread @ ADDRESS' when it has none or shares one with another."
        ),
        "runtime.cpu": FieldDoc(
            "Its cycles over the cycles every thread but the idle ones ran, over the usage "
            "window: the TUI's Load %. Null on a build without CONFIG_THREAD_RUNTIME_STATS.",
            Unit.PERCENT,
        ),
        "runtime.cpu_normalized": FieldDoc(
            "Its cycles over all cycles, idle included, over the usage window: the TUI's CPU %. "
            "Null on a build without CONFIG_THREAD_RUNTIME_STATS.",
            Unit.PERCENT,
        ),
        "runtime.is_active": FieldDoc("It ran since the previous poll."),
        "runtime.stack_watermark": FieldDoc(
            "The most of its stack it ever used, which holds between polls. Null without "
            "CONFIG_INIT_STACKS.",
            Unit.BYTES,
        ),
        "runtime.stack_watermark_percent": FieldDoc(
            "stack_watermark over stack_size.", Unit.PERCENT
        ),
        "runtime.is_cpu_coherent": FieldDoc(
            "Its cycle counters were read with no thread switch between them, so cpu and "
            "cpu_normalized are of one instant. Null where that is not known."
        ),
        "priority": FieldDoc("Its priority. Negative is cooperative, lower runs first."),
        "state": FieldDoc("Zephyr's raw thread state bits (_THREAD_* in kernel_structs.h)."),
        "user_options": FieldDoc("Its K_* option bits, such as K_FP_REGS."),
        "entry_point": FieldDoc("Its entry function's address.", Unit.ADDRESS),
        "entry_symbol": FieldDoc("Its entry function's name, if the ELF knows."),
        "entry_site": FieldDoc(
            "The source path and line its entry function is defined at, if the ELF knows."
        ),
        "is_idle": FieldDoc("The idle thread of a CPU. zview lists it nowhere."),
        "is_dead": FieldDoc(
            "It ended, by returning from its entry function or by an abort, a fatal error's "
            "included. Its other fields are as last read alive, its shares 0."
        ),
    }

    def state(self, info: ThreadInfo) -> State | None:
        """
        Dead, or its CPU share, busy when it ran in the last frame, on a build
        that counts usage.
        """
        runtime = info.runtime
        if info.is_dead:
            return State(0.0, "dead", level())
        if runtime is None or runtime.cpu_normalized is None:
            return None
        text = "running" if runtime.is_active else "waiting"
        return State(runtime.cpu_normalized, text, level(is_busy=runtime.is_active))

    def listed(self, info: ThreadInfo) -> bool:
        """Every thread but the idle thread of each CPU."""
        return not info.is_idle

    def dump(self, info: ThreadInfo) -> str:
        watermark = getattr(info.runtime, "stack_watermark", None)
        watermark = "-" if watermark is None else watermark
        size = "-" if info.stack_size is None else info.stack_size
        dead = " dead" if info.is_dead else ""
        return f"thread {info.name:30s} stack={size:>6}  watermark={watermark}{dead}"
