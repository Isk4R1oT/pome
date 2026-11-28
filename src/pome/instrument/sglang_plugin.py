"""SGLang adapter: PoME capture for SGLang (pinned to 0.5.10.post1 sources).

Same buffer-mode design as the vLLM plugin (v0.4): no engine configuration
changes, CUDA-graph safe, fail-closed (a capture error never breaks serving).

- Injection: SGLang's native out-of-tree hook. With
  `SGLANG_EXTERNAL_MODEL_PACKAGE=pome.instrument.sglang_ext` the model
  registry imports our package inside every model-loading process
  (scheduler / TP workers, spawn-safe); the import applies the patches.
- Gather: `LogitsProcessor.forward` receives final-norm hidden states
  [num_tokens, H] for EVERY architecture, so one patch covers all models.
  Rows are index_select'ed into persistent device buffers inside the
  (possibly CUDA-graph-captured) forward — replay-safe by construction:
  capture records buffer addresses, replay uses whatever indices they hold.
- Snapshot: `ModelRunner.forward` pre-hook plans the step's row set on CPU
  from the ForwardBatch (mode, host-side pool slots, extend lens, spec
  draft_token_num) and pushes gather indices into the shared buffer. Pool
  slots arrive as plain ints attached to the batch in the scheduler thread —
  the GPU `req_pool_indices` tensor is never read back (a .cpu() there
  syncs the worker on the in-flight forward every step).
  Draft-worker runners (EAGLE) are skipped: only target-model rows are
  proof material.
- Attribution: request ids ride the engine's own objects —
  `ScheduleBatch.get_model_worker_batch` attaches them in the scheduler
  thread, `ForwardBatch.init_new` propagates them — so attribution stays
  correct under the overlap scheduler (separate worker thread) with no
  shared mutable state between threads.
- Spec decoding (EAGLE target-verify): all draft rows are captured and keyed
  by absolute position; the last write wins, matching the accepted
  transcript (rejected draft tails are recomputed by the next verify pass).

The ingestion layer (position-keyed streams, prompt hashing, throttled
flush) intentionally mirrors the vLLM plugin; the two engine integrations
evolve independently.
"""

from __future__ import annotations

import atexit
import itertools
import os
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_CAPTURE_DIR = Path(os.environ.get("POME_CAPTURE_DIR", "/tmp/pome_capture"))
_PATCHED = False
_DEBUG = os.environ.get("POME_DEBUG", "") == "1"


def _dbg(event: str, **kw: Any) -> None:
    if not _DEBUG:
        return
    import json

    with open(os.environ.get("POME_DEBUG_LOG", "/tmp/pome_sglang_debug.jsonl"), "a") as fh:
        fh.write(json.dumps({"event": event, **kw}) + "\n")


# ------------------------------------------------------------------ ingestion
@dataclass
class _Step:
    slot_to_req: dict[int, str] = field(default_factory=dict)
    n_logits: int = 0
    row_slot: np.ndarray | None = None  # gathered row -> req_pool slot
    row_pos: np.ndarray | None = None  # gathered row -> absolute position
    positions_gpu: Any = None
    capture: bool = False


_STEP = _Step()
_PROMPTS: dict[str, list[int]] = {}


@dataclass
class _Stream:
    req_id: str = ""
    prompt_hash: str | None = None
    rows_by_pos: dict[int, np.ndarray] = field(default_factory=dict)
    order: int = 0
    adds: int = 0
    flushed_adds: int = 0

    def add(self, row: np.ndarray, pos: int | None) -> None:
        if pos is None:
            pos = -(10**9) - self.order
            self.order += 1
        self.rows_by_pos[pos] = row
        self.adds += 1

    def sorted_rows(self) -> list[np.ndarray]:
        return [self.rows_by_pos[k] for k in sorted(self.rows_by_pos)]

    def flush(self) -> None:
        if self.prompt_hash is None or not self.rows_by_pos:
            return
        self.flushed_adds = self.adds
        _CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        n = next(_TMP_COUNTER)
        tmp = _CAPTURE_DIR / f".{self.prompt_hash}.{n}.tmp.npy"
        np.save(tmp, np.stack(self.sorted_rows()))
        tmp.replace(_CAPTURE_DIR / f"{self.prompt_hash}.npy")
        if self.req_id:
            # request-unique name (SGLang's rid IS the API response id, so the
            # provider's prefix lookup finds it exactly)
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.req_id)
            with suppress(Exception):
                target = _CAPTURE_DIR / f"{safe}.npy"
                target.unlink(missing_ok=True)
                os.link(_CAPTURE_DIR / f"{self.prompt_hash}.npy", target)


_STREAMS: dict[str, _Stream] = {}
_FLUSH_EXEC: Any = None
_TMP_COUNTER = itertools.count()


def _flush_async(stream: _Stream) -> None:
    global _FLUSH_EXEC  # noqa: PLW0603
    if _FLUSH_EXEC is None:
        import concurrent.futures as cf

        _FLUSH_EXEC = cf.ThreadPoolExecutor(max_workers=1)
    _FLUSH_EXEC.submit(stream.flush)


def _sweeper_loop() -> None:
    """Flushes stream tails (see the vLLM plugin: throttled per-add flushes
    leave the last rows of an idle-finished request to this sweeper)."""
    import time

    while True:
        time.sleep(0.5)
        with suppress(Exception):
            _collect_staged(block=False)
        for stream in list(_STREAMS.values()):
            if stream.prompt_hash is not None and stream.adds != stream.flushed_adds:
                _flush_async(stream)


import threading  # noqa: E402

threading.Thread(target=_sweeper_loop, daemon=True).start()


def _flush_all() -> None:
    with suppress(Exception):
        _collect_staged(block=True)
    for stream in _STREAMS.values():
        stream.flush()


atexit.register(_flush_all)


def _prompt_hash(token_ids: list[int]) -> str:
    import hashlib

    blob = b"".join(t.to_bytes(4, "big") for t in token_ids)
    return hashlib.sha256(blob).hexdigest()[:24]


def _ingest_rows(rows: np.ndarray, step: _Step) -> None:
    if step.row_slot is None:
        return
    positions = step.row_pos.tolist() if step.row_pos is not None else [None] * len(step.row_slot)
    for i in range(min(len(step.row_slot), len(rows))):
        req_id = step.slot_to_req.get(int(step.row_slot[i]))
        if req_id is None:
            continue
        stream = _STREAMS.setdefault(req_id, _Stream(req_id=req_id))
        if stream.prompt_hash is None:
            pids = _PROMPTS.get(req_id)
            if pids is not None:
                stream.prompt_hash = _prompt_hash(pids)
        stream.add(rows[i], positions[i] if i < len(positions) else None)
        if stream.prompt_hash is not None and stream.adds % 16 == 0:
            _flush_async(stream)


# ------------------------------------------------------------------- row plan
def _plan_rows(
    mode: str,
    slots: np.ndarray,
    extend_lens: list[int] | None,
    draft_token_num: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """(gather_idx, row_slot) for this step, or None to skip capture.

    Pure numpy — unit-tested without torch/GPU. `mode` is the ForwardMode
    name; `slots` are req_pool_indices in batch order. gather_idx selects
    rows in the flattened hidden states; row_slot maps each gathered row
    back to its request's pool slot.
    """
    n = len(slots)
    if n == 0:
        return None
    if mode == "DECODE":
        return np.arange(n, dtype=np.int64), slots.copy()
    if mode == "TARGET_VERIFY":
        k = max(int(draft_token_num), 1)
        return (
            np.arange(n * k, dtype=np.int64),
            np.repeat(slots, k),
        )
    if mode == "EXTEND":
        if not extend_lens:
            return None
        last = np.cumsum(np.asarray(extend_lens, dtype=np.int64)) - 1
        return last.astype(np.int64), slots.copy()
    return None


# ------------------------------------------------------------------- buffers
class _Buffers:
    """Persistent device buffers shared with the captured graph."""

    idx: Any = None  # int64 [max_rows] (device)
    out: Any = None  # model dtype [max_rows, H] (device)
    idx_host: Any = None  # pinned int64 [max_rows]
    max_rows: int = 0
    # pipelined D2H ring (see the vLLM plugin): copies of step N are read at
    # step N+1, no torch.cuda.synchronize on the hot path
    rows_ring: list = []  # 2 x pinned [max_rows, H]
    pos_ring: list = []  # 2 x pinned [max_rows]
    events: list = []  # 2 x cuda.Event


_BUFFERS = _Buffers()

# fixed generous bound: decode graphs bake m = min(max_rows, padded_bs), and
# eager prefills only need one row per request; 4096 rows x hidden x 2B is
# a few MB — cheap insurance against any batch shape
_MAX_ROWS = 4096


def _lazy_buffers(yf: Any) -> bool:
    """Allocate persistent buffers on the first forward call (graph warmup,
    eager). Returns False when the caller's hidden size does not match an
    already-allocated buffer (e.g. a draft model with different width)."""
    if _BUFFERS.idx is not None:
        return int(yf.shape[-1]) == int(_BUFFERS.out.shape[1])
    import torch

    hidden = int(yf.shape[-1])
    _BUFFERS.max_rows = _MAX_ROWS
    _BUFFERS.idx = torch.zeros(_MAX_ROWS, dtype=torch.int64, device="cuda")
    _BUFFERS.out = torch.zeros(_MAX_ROWS, hidden, dtype=yf.dtype, device="cuda")
    _BUFFERS.idx_host = torch.zeros(_MAX_ROWS, dtype=torch.int64, device="cpu", pin_memory=True)
    for _ in range(2):
        _BUFFERS.rows_ring.append(
            torch.zeros(_MAX_ROWS, hidden, dtype=torch.float32, device="cpu", pin_memory=True)
        )
        _BUFFERS.pos_ring.append(
            torch.zeros(_MAX_ROWS, dtype=torch.int64, device="cpu", pin_memory=True)
        )
        _BUFFERS.events.append(torch.cuda.Event())
    return True


def _is_last_pp_rank(runner: Any) -> bool:
    last = True
    with suppress(Exception):
        last = bool(runner.pp_group.is_last_rank)
    return last


def _snapshot(runner: Any, forward_batch: Any) -> None:
    """Plan this step's gather on CPU and push indices into the buffer.

    Runs in the worker thread right before the (possibly captured) forward,
    so the H2D copy below is stream-ordered before the replay that reads it.
    """
    _STEP.capture = False
    if getattr(runner, "is_draft_worker", False):
        return  # EAGLE draft model rows are not proof material
    if not _is_last_pp_rank(runner):
        return
    rids = getattr(forward_batch, "pome_rids", None)
    if not rids:
        return
    host_slots = getattr(forward_batch, "pome_slots", None)
    if not host_slots:
        return  # no host-side attribution; NEVER read req_pool_indices here —
        # it lives on the GPU and a .cpu() syncs the worker on the in-flight
        # forward every step (measured 13ms/step on the vLLM side)
    slots = np.asarray(host_slots, dtype=np.int64).reshape(-1)
    if slots.size == 0:
        return
    mode = getattr(getattr(forward_batch, "forward_mode", None), "name", "")
    spec_info = getattr(forward_batch, "spec_info", None)
    draft_token_num = int(getattr(spec_info, "draft_token_num", 1) or 1)
    extend_lens = getattr(forward_batch, "pome_extend_lens", None)
    plan = _plan_rows(mode, slots, extend_lens, draft_token_num)
    if plan is None:
        return
    gather_idx, row_slot = plan
    n = int(gather_idx.shape[0])
    if _BUFFERS.idx is None:
        return  # buffers appear on the first forward (graph warmup)
    m = min(n, _BUFFERS.max_rows)
    flat_len = int(forward_batch.input_ids.shape[0])  # python metadata, no sync
    host = _BUFFERS.idx_host.numpy()
    host[:m] = gather_idx[:m]
    if m < _BUFFERS.max_rows:
        host[m:] = 0
    np.clip(host, 0, max(flat_len - 1, 0), out=host)
    _BUFFERS.idx.copy_(_BUFFERS.idx_host, non_blocking=True)

    _STEP.slot_to_req = {int(s): str(r) for s, r in zip(slots.tolist(), rids, strict=False)}
    _STEP.row_slot = row_slot
    _STEP.n_logits = n
    _STEP.row_pos = None
    _STEP.positions_gpu = getattr(forward_batch, "positions", None)
    _STEP.capture = True
    _dbg("snapshot", mode=mode, rows=n, reqs=len(rids))


@dataclass
class _Staged:
    """One in-flight D2H stage: a past step's rows, read when its event fires."""

    slot: int
    event: Any
    n: int
    step: _Step


_STAGED: list[_Staged] = []
_STAGE_LOCK = threading.Lock()
_RING_NEXT = 0


def _collect_staged(block: bool = False) -> None:
    with _STAGE_LOCK:
        remaining: list[_Staged] = []
        for staged in _STAGED:
            if block:
                staged.event.synchronize()
            elif not staged.event.query():
                remaining.append(staged)
                continue
            rows = _BUFFERS.rows_ring[staged.slot].numpy()[: staged.n].copy()
            staged.step.row_pos = _BUFFERS.pos_ring[staged.slot].numpy()[: staged.n].copy()
            _dbg("drain", rows=staged.n)
            _ingest_rows(rows, staged.step)
        _STAGED[:] = remaining


def _drain() -> None:
    """Stage this step's rows/positions for async D2H; ingest the previous
    step's stage. No device-wide sync on the hot path."""
    global _RING_NEXT  # noqa: PLW0603
    _collect_staged(block=False)
    if not _STEP.capture or _BUFFERS.out is None or _STEP.n_logits == 0:
        return
    if _STEP.row_slot is None:
        return
    n = min(_STEP.n_logits, _BUFFERS.max_rows, len(_STEP.row_slot))
    if n <= 0:
        return
    with _STAGE_LOCK:
        slot = _RING_NEXT
        _RING_NEXT = (_RING_NEXT + 1) % len(_BUFFERS.rows_ring)
        for staged in [s for s in _STAGED if s.slot == slot]:
            _STAGED.remove(staged)
            staged.event.synchronize()
            rows = _BUFFERS.rows_ring[slot].numpy()[: staged.n].copy()
            staged.step.row_pos = _BUFFERS.pos_ring[slot].numpy()[: staged.n].copy()
            _ingest_rows(rows, staged.step)
        if _STEP.positions_gpu is not None:
            with suppress(Exception):
                pos_sel = _STEP.positions_gpu[_BUFFERS.idx[:n]]
                _BUFFERS.pos_ring[slot][:n].copy_(pos_sel[:n], non_blocking=True)
        _BUFFERS.rows_ring[slot][:n].copy_(_BUFFERS.out[:n], non_blocking=True)  # casts to fp32
        event = _BUFFERS.events[slot]
        event.record()
        meta = _Step(
            slot_to_req=_STEP.slot_to_req,
            n_logits=n,
            row_slot=_STEP.row_slot,
        )
        _STAGED.append(_Staged(slot=slot, event=event, n=n, step=meta))


# -------------------------------------------------------------------- patches
def _patch_model_runner() -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    original = ModelRunner.forward
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            _snapshot(self, forward_batch)
        except Exception as exc:  # noqa: BLE001
            _STEP.capture = False
            _dbg("snapshot_error", error=str(exc)[:120])
        out = original(self, forward_batch, *args, **kwargs)
        try:
            _drain()
        except Exception as exc:  # noqa: BLE001
            _dbg("drain_error", error=str(exc)[:120])
        return out

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    ModelRunner.forward = wrapped


def _patch_logits_processor() -> None:
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessor

    original = LogitsProcessor.forward
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(
        self: Any,
        input_ids: Any,
        hidden_states: Any,
        lm_head: Any,
        logits_metadata: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # UNCONDITIONAL gather (buffers-only guard), exactly like the vLLM
        # plugin: this forward gets baked into CUDA graphs at capture time,
        # so any per-step Python condition would freeze at capture and the
        # gather would never replay. Buffers are allocated on the first call
        # (graph warmup runs eager, before capture). Draft-model forwards may
        # write the buffer too — harmless: only target steps drain it, and a
        # target step's gather always runs between a draft step and its drain.
        if hidden_states is not None:
            yf = hidden_states
            if yf.dim() == 3:
                yf = yf.reshape(-1, yf.shape[-1])
            if _lazy_buffers(yf):
                m = min(_BUFFERS.max_rows, yf.shape[0])
                if m > 0:
                    # device clamp with a COMPILE-TIME-STATIC bound: captured
                    # buckets may be smaller than indices left by a previous,
                    # larger step
                    idx = _BUFFERS.idx[:m].clamp(max=yf.shape[0] - 1)
                    if yf.dtype == _BUFFERS.out.dtype:
                        torch.index_select(yf, 0, idx, out=_BUFFERS.out[:m])
                    else:  # rare: norm returns a wider dtype than the weights
                        _BUFFERS.out[:m].copy_(torch.index_select(yf, 0, idx))
        return original(self, input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs)

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    LogitsProcessor.forward = wrapped


def _patch_scheduler() -> None:
    from sglang.srt.managers.scheduler import Scheduler

    original = Scheduler.handle_generate_request
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(self: Any, recv_req: Any, *args: Any, **kwargs: Any) -> Any:
        with suppress(Exception):
            ids = getattr(recv_req, "input_ids", None)
            if ids is not None:
                _PROMPTS[str(recv_req.rid)] = list(ids)
        return original(self, recv_req, *args, **kwargs)

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    Scheduler.handle_generate_request = wrapped


def _patch_schedule_batch() -> None:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    original = ScheduleBatch.get_model_worker_batch
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        mwb = original(self, *args, **kwargs)
        with suppress(Exception):
            # rids and pool slots ride the engine's own batch object into the
            # worker thread — no shared mutable state under the overlap
            # scheduler. Slots come from the HOST-side Req objects: reading
            # them off forward_batch.req_pool_indices would .cpu()-sync the
            # worker on the in-flight forward every step (the exact stall the
            # vLLM plugin had).
            mwb.pome_rids = [str(r.rid) for r in self.reqs]
            mwb.pome_slots = [int(r.req_pool_idx) for r in self.reqs]
        return mwb

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    ScheduleBatch.get_model_worker_batch = wrapped


def _patch_forward_batch() -> None:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    original = ForwardBatch.init_new
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(batch: Any, model_runner: Any, *args: Any, **kwargs: Any) -> Any:
        ret = original(batch, model_runner, *args, **kwargs)
        with suppress(Exception):
            rids = getattr(batch, "pome_rids", None)
            slots = getattr(batch, "pome_slots", None)
            if rids is None:
                reqs = getattr(batch, "reqs", None)  # spec v1: ScheduleBatch passed directly
                if reqs is not None:
                    rids = [str(r.rid) for r in reqs]
                    slots = [int(r.req_pool_idx) for r in reqs]
            ret.pome_rids = rids
            ret.pome_slots = slots
            lens = getattr(batch, "extend_seq_lens", None)
            if lens is None:
                lens = getattr(batch, "extend_lens", None)
            if isinstance(lens, (list, tuple)):
                ret.pome_extend_lens = [int(x) for x in lens]
        return ret

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    ForwardBatch.init_new = wrapped


def register() -> None:
    """Apply all patches. Called by pome.instrument.sglang_ext on import,
    which SGLang triggers via SGLANG_EXTERNAL_MODEL_PACKAGE in every
    model-loading process."""
    global _PATCHED  # noqa: PLW0603
    if _PATCHED:
        return
    import importlib

    # import targets fully BEFORE patching; safe during the registry's own
    # import because ModelRegistry is bound before the external package loads
    for mod in (
        "sglang.srt.model_executor.model_runner",
        "sglang.srt.layers.logits_processor",
        "sglang.srt.managers.scheduler",
        "sglang.srt.managers.schedule_batch",
        "sglang.srt.model_executor.forward_batch_info",
    ):
        importlib.import_module(mod)
    _patch_model_runner()
    _patch_logits_processor()
    _patch_scheduler()
    _patch_schedule_batch()
    _patch_forward_batch()
    _PATCHED = True
