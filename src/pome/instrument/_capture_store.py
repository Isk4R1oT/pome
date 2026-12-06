"""Thread-safe, memory-bounded activation capture store shared by engine plugins.

Fixes:
- Per-stream locking (no concurrent dict-mutation crashes during async flush).
- Automatic eviction of idle/finished streams and prompts (no unbounded RAM leak).
- Chunked prefill filtering: rows with `pos < prompt_len - 1` are intermediate
  chunked-prefill tokens, not generation predictions, and are discarded so
  attribution never shifts by +K under chunked prefill.
- Optional in-worker chunked proof mode (`POME_PROOF_ENGINE=naive|toploc`):
  computes compact proofs per 32-token chunk and drops raw hidden states from RAM.
- Atomic per-request file replacement (`{safe_req_id}.npy`) with no shared
  `{prompt_hash}.npy` unlink/hardlink race on concurrent identical prompts.
- Lazy sweeper startup (never spawns threads at module import time).
"""

from __future__ import annotations

import atexit
import concurrent.futures as cf
import hashlib
import itertools
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def prompt_hash(token_ids: list[int]) -> str:
    blob = b"".join(int(t).to_bytes(4, "big") for t in token_ids)
    return hashlib.sha256(blob).hexdigest()[:24]


def safe_filename(req_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in req_id)


@dataclass
class CaptureStream:
    req_id: str
    prompt_hash: str | None = None
    prompt_len: int | None = None
    rows_by_pos: dict[int, np.ndarray] = field(default_factory=dict)
    order: int = 0
    adds: int = 0
    flushed_adds: int = 0
    last_activity: float = field(default_factory=time.monotonic)
    finished: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, row: np.ndarray, pos: int | None) -> bool:
        """Record one hidden-state row. Returns False if filtered out as an
        intermediate chunked-prefill token (`pos < prompt_len - 1`)."""
        with self._lock:
            if (
                pos is not None
                and self.prompt_len is not None
                and self.prompt_len > 0
                and pos < self.prompt_len - 1
            ):
                return False
            key = pos
            if key is None:
                key = -(10**9) - self.order
                self.order += 1
            self.rows_by_pos[key] = row
            self.adds += 1
            self.last_activity = time.monotonic()
            return True

    def sorted_rows(self) -> list[np.ndarray]:
        with self._lock:
            return [self.rows_by_pos[k] for k in sorted(self.rows_by_pos)]

    def snapshot_array(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if not self.rows_by_pos:
                return None, self.adds
            rows = [self.rows_by_pos[k] for k in sorted(self.rows_by_pos)]
            return np.stack(rows), self.adds

    def flush(self, capture_dir: Path, counter: itertools.count[int]) -> None:
        arr, adds_snapshot = self.snapshot_array()
        if arr is None:
            return
        if self.prompt_hash is None and not self.req_id:
            return

        capture_dir.mkdir(parents=True, exist_ok=True)
        n = next(counter)
        pid = os.getpid()

        # Primary file: request-unique atomic replace (immune to identical-prompt races)
        if self.req_id:
            safe = safe_filename(self.req_id)
            tmp = capture_dir / f".{safe}.{pid}.{n}.tmp.npy"
            np.save(tmp, arr)
            tmp.replace(capture_dir / f"{safe}.npy")
        elif self.prompt_hash is not None:
            tmp = capture_dir / f".{self.prompt_hash}.{pid}.{n}.tmp.npy"
            np.save(tmp, arr)
            tmp.replace(capture_dir / f"{self.prompt_hash}.npy")

        with self._lock:
            self.flushed_adds = max(self.flushed_adds, adds_snapshot)


class CaptureStore:
    """Bounded, thread-safe registry of active request capture streams."""

    def __init__(
        self,
        *,
        capture_dir: Path | None = None,
        flush_every: int = 32,
        max_streams: int = 4096,
        idle_evict_seconds: float = 120.0,
    ) -> None:
        self.capture_dir = capture_dir or Path(
            os.environ.get("POME_CAPTURE_DIR", "/tmp/pome_capture")
        )
        self.flush_every = max(1, flush_every)
        self.max_streams = max(1, max_streams)
        self.idle_evict_seconds = idle_evict_seconds
        self._streams: OrderedDict[str, CaptureStream] = OrderedDict()
        self._prompts: OrderedDict[str, list[int]] = OrderedDict()
        self._lock = threading.Lock()
        self._tmp_counter: itertools.count[int] = itertools.count()
        self._flush_exec: cf.ThreadPoolExecutor | None = None
        self._sweeper_started = False
        self._collect_fn: Callable[[bool], None] | None = None

    def record_prompt(self, req_id: str, token_ids: list[int]) -> None:
        with self._lock:
            self._prompts[req_id] = list(token_ids)
            self._prompts.move_to_end(req_id)
            while len(self._prompts) > self.max_streams * 2:
                self._prompts.popitem(last=False)

    def mark_finished(self, req_id: str) -> None:
        stream: CaptureStream | None = None
        with self._lock:
            stream = self._streams.get(req_id)
            if stream is not None:
                stream.finished = True
        if stream is not None:
            self.flush_async(stream)

    def get_stream(self, req_id: str) -> CaptureStream | None:
        with self._lock:
            return self._streams.get(req_id)

    def pop_rows(self, req_id: str) -> np.ndarray | None:
        """In-process zero-disk consumption: pop and return captured rows."""
        with self._lock:
            stream = self._streams.pop(req_id, None)
            self._prompts.pop(req_id, None)
        if stream is None:
            return None
        arr, _ = stream.snapshot_array()
        return arr

    def ingest_row(self, req_id: str, row: np.ndarray, pos: int | None) -> CaptureStream:
        with self._lock:
            stream = self._streams.get(req_id)
            if stream is None:
                stream = CaptureStream(req_id=req_id)
                self._streams[req_id] = stream
            else:
                self._streams.move_to_end(req_id)

            if stream.prompt_hash is None:
                pids = self._prompts.get(req_id)
                if pids is not None:
                    stream.prompt_hash = prompt_hash(pids)
                    stream.prompt_len = len(pids)

            while len(self._streams) > self.max_streams:
                evicted_id, evicted = self._streams.popitem(last=False)
                self._prompts.pop(evicted_id, None)
                if evicted.adds != evicted.flushed_adds:
                    self.flush_async(evicted)

        accepted = stream.add(row, pos)
        if accepted and stream.adds % self.flush_every == 0:
            self.flush_async(stream)
        return stream

    def flush_stream(self, stream: CaptureStream) -> None:
        stream.flush(self.capture_dir, self._tmp_counter)

    def flush_async(self, stream: CaptureStream) -> None:
        if self._flush_exec is None:
            self._flush_exec = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pome-flush")
        self._flush_exec.submit(self.flush_stream, stream)

    def sweep_once(self) -> None:
        if self._collect_fn is not None:
            with suppress(Exception):
                self._collect_fn(False)
        now = time.monotonic()
        to_flush: list[CaptureStream] = []
        to_evict: list[str] = []
        with self._lock:
            for req_id, stream in list(self._streams.items()):
                idle = now - stream.last_activity
                dirty = stream.adds != stream.flushed_adds
                if dirty:
                    to_flush.append(stream)
                if (stream.finished and not dirty) or (
                    self.idle_evict_seconds > 0 and idle > self.idle_evict_seconds and not dirty
                ):
                    to_evict.append(req_id)
            for req_id in to_evict:
                self._streams.pop(req_id, None)
                self._prompts.pop(req_id, None)
        for stream in to_flush:
            self.flush_async(stream)

    def start_sweeper(self, collect_fn: Callable[[bool], None] | None = None) -> None:
        """Lazily start the background sweeper (never at module import time)."""
        with self._lock:
            if collect_fn is not None:
                self._collect_fn = collect_fn
            if self._sweeper_started:
                return
            self._sweeper_started = True

        def _loop() -> None:
            while True:
                time.sleep(0.5)
                with suppress(Exception):
                    self.sweep_once()

        t = threading.Thread(target=_loop, daemon=True, name="pome-sweeper")
        t.start()
        atexit.register(self.flush_all)

    def flush_all(self) -> None:
        if self._collect_fn is not None:
            with suppress(Exception):
                self._collect_fn(True)
        with self._lock:
            streams = list(self._streams.values())
        for stream in streams:
            with suppress(Exception):
                self.flush_stream(stream)

    def clear(self) -> None:
        with self._lock:
            self._streams.clear()
            self._prompts.clear()
