# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

"""RecordingScraper: AbstractScraper wrapper that streams every call to a gzipped NDJSON file."""

import contextlib
import gzip
import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import IO

from zview import __version__
from zview.backend.base import AbstractScraper, CoreState, Read, ReplayError
from zview.selection import Selection

logger = logging.getLogger("zview.recording")

# /3 added the header's ``features`` list, /4 the reads that raised, /5 the
# header's ``selection``, and /6 patterns that imply nothing.
SCHEMA_VERSION = "zview-recording/6"


class RecordingScraper(AbstractScraper):
    """
    AbstractScraper wrapper that emits each call as one NDJSON line.
    First line is a header ({schema, zview, endianess, created_at, features,
    selection, source}); ``read_bytes`` payloads are hex-encoded.
    """

    def __init__(self, wrapped: AbstractScraper, out_path: Path | str):
        super().__init__(target_mcu=None)
        self._wrapped = wrapped
        self._out_path = Path(out_path)
        self._fp: IO | None = None
        self._stack = ExitStack()
        self.endianess = wrapped.endianess
        self._features: tuple[str, ...] = ()
        self._selection = Selection()
        self._source: dict = {}
        # A recording of a replay keeps the read shape of the one it replays.
        self.is_live = wrapped.is_live

    @property
    def features(self) -> tuple[str, ...] | None:
        """The features of the replay this records, None over a live target."""
        return getattr(self._wrapped, "features", None)

    @property
    def selection(self) -> Selection | None:
        """The selection of the replay this records, None over a live target."""
        return getattr(self._wrapped, "selection", None)

    def declare_features(self, features: Sequence[str]) -> None:
        """
        Declare which polling features this session samples.

        Must be called before ``connect``, which writes the header; a later
        call is ignored with a warning.
        """
        if self._fp is not None:
            logger.warning("Recording header already written; feature declaration ignored.")
            return

        self._features = tuple(features)

    def declare_selection(self, selection: Selection) -> None:
        """
        Declare which rows this session reads, so its replay reads them alike.

        Must be called before ``connect``, which writes the header; a later
        call is ignored with a warning.
        """
        if self._fp is not None:
            logger.warning("Recording header already written; selection declaration ignored.")
            return

        self._selection = selection

    def declare_source(self, source: dict) -> None:
        """
        Declare what this session reads through and how often: the runner, its
        target and clock, and the period.

        Must be called before ``connect``, which writes the header; a later
        call is ignored with a warning.
        """
        if self._fp is not None:
            logger.warning("Recording header already written; source declaration ignored.")
            return

        self._source = dict(source)

    def _open(self) -> None:
        """Open the gzip stream and write the header. Idempotent."""
        if self._fp is not None:
            return
        # File lifetime spans connect()/disconnect(), tracked via ExitStack.
        # SIM115's syntactic check does not recognize ExitStack.enter_context.
        self._fp = self._stack.enter_context(
            gzip.open(self._out_path, "wt", encoding="utf-8")  # noqa: SIM115
        )
        header = {
            "schema": SCHEMA_VERSION,
            "zview": __version__,
            "endianess": self.endianess,
            "created_at": time.time(),
            "features": list(self._features),
            "selection": self._selection.to_header(),
            "source": self._source,
        }
        self._fp.write(json.dumps(header) + "\n")

    def _emit(self, op: str, args: dict, result=None, error: dict | None = None) -> None:
        """Append one call entry: ``{t, op, args[, result | error]}``. ``t`` is monotonic."""
        if self._fp is None:
            return
        entry: dict = {"t": time.perf_counter(), "op": op, "args": args}
        if result is not None:
            entry["result"] = result
        if error is not None:
            entry["error"] = error
        self._fp.write(json.dumps(entry) + "\n")

    @contextlib.contextmanager
    def _failure_recorded(self, op: str, args: dict) -> Iterator[None]:
        """
        Record the error a read raises as its entry, then let it propagate. A
        replayed source's own errors are not reads of the target, so they are
        not recorded.
        """
        try:
            yield
        except ReplayError:
            raise
        except Exception as e:
            self._emit(op, args, error={"kind": type(e).__name__, "message": str(e)})
            raise

    def connect(self) -> None:
        self._open()
        self._wrapped.connect()
        self.endianess = self._wrapped.endianess
        self._is_connected = self._wrapped.is_connected
        self._emit("connect", {})

    def disconnect(self) -> None:
        self._wrapped.disconnect()
        self._is_connected = self._wrapped.is_connected
        self._emit("disconnect", {})
        self._stack.close()
        self._fp = None

    def begin_batch(self) -> None:
        self._wrapped.begin_batch()
        self._emit("begin_batch", {})

    def end_batch(self) -> None:
        self._wrapped.end_batch()
        self._emit("end_batch", {})

    def core_state(self) -> CoreState | None:
        return self._wrapped.core_state()

    @property
    def direct(self) -> AbstractScraper:
        """The wrapped probe: what it reads is left out of the recording."""
        return self._wrapped.direct

    def read_bytes(self, at: int, amount: int) -> bytes:
        args = {"at": at, "amount": amount}
        with self._failure_recorded("read_bytes", args):
            result = self._wrapped.read_bytes(at, amount)
        self._emit("read_bytes", args, bytes(result).hex())
        return result

    def _record_read(self, op: str, fn, at: int, amount: int) -> Sequence[int]:
        args = {"at": at, "amount": amount}
        with self._failure_recorded(op, args):
            result = fn(at, amount)
        self._emit(op, args, list(result))
        return result

    def read8(self, at: int, amount: int = 1) -> Sequence[int]:
        return self._record_read("read8", self._wrapped.read8, at, amount)

    def read32(self, at: int, amount: int = 1) -> Sequence[int]:
        return self._record_read("read32", self._wrapped.read32, at, amount)

    def read64(self, at: int, amount: int = 1) -> Sequence[int]:
        return self._record_read("read64", self._wrapped.read64, at, amount)

    def read_many(self, reads: Sequence[Read]) -> Iterator[bytes | Sequence[int]]:
        """Each read as its own entry, so a replay serves the batch one read at a time."""
        results = self._wrapped.read_many(reads)
        for method, at, amount in reads:
            args = {"at": at, "amount": amount}
            with self._failure_recorded(method, args):
                result = next(results)
            self._emit(
                method, args, bytes(result).hex() if method == "read_bytes" else list(result)
            )
            yield result
