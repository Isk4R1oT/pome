"""SGLang adapter: PoME activation capture for SGLang (v0.5+ compatible).

Same CUDA-graph-safe, zero-sync capture design as the vLLM plugin:
- Hooks `LogitsProcessor.forward` (model-agnostic across all architectures).
- Double-buffered pinned H2D `idx_host_ring` prevents async DMA races under
  SGLang's overlap scheduler.
- Captures into native model dtype (`bf16`/`fp16`) on both GPU and pinned D2H
  ring (avoiding per-step cast overhead on `cudaMemcpyAsync`).
- Guards `tp_rank == 0`, `is_last_pp_rank`, and `not is_draft_worker`.
- Handles `DECODE`, `TARGET_VERIFY`, `EXTEND`, and `MIXED` modes while filtering
  zero-extend full-cache-hit entries and intermediate chunked-prefill positions.
- Uses `CaptureStore` for bounded memory, thread-safe flushes, and lazy sweeper.
"""

from __future__ import annotations

import importlib
import os
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pome.instrument._capture_store import CaptureStore, CaptureStream, prompt_hash

_STORE = CaptureStore(
    capture_dir=Path(os.environ.get("POME_CAPTURE_DIR", "/tmp/pome_capture")),
    flush_every=int(os.environ.get("POME_FLUSH_EVERY", "32")),
)

# Compatibility aliases for tests
_CAPTURE_DIR = _STORE.capture_dir
_STREAMS = _STORE._streams
_PROMPTS = _STORE._prompts
_Stream = CaptureStream
_prompt_hash = prompt_hash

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
    row_slot: np.ndarray | None = None
    row_pos: np.ndarray | None = None
    positions_gpu: Any = None
    capture: bool = False


_STEP = _Step()


def _reset_step() -> None:
    _STEP.slot_to_req = {}
    _STEP.n_logits = 0
    _STEP.row_slot = None
    _STEP.row_pos = None
    _STEP.positions_gpu = None
    _STEP.capture = False


def _ingest_rows(rows: np.ndarray, step: _Step) -> None:
    if step.row_slot is None:
        return
    positions = (
        step.row_pos.tolist() if step.row_pos is not None else [None] * len(step.row_slot)
    )
    for i in range(min(len(step.row_slot), len(rows))):
        req_id = step.slot_to_req.get(int(step.row_slot[i]))
        if req_id is None:
            continue
        raw_pos = positions[i] if i < len(positions) else None
        pos = int(raw_pos) if raw_pos is not None else None
        _STORE.ingest_row(req_id, rows[i], pos)


# ------------------------------------------------------------------- row plan
def _plan_rows(
    mode: str,
    slots: np.ndarray,
    extend_lens: list[int] | None,
    draft_token_num: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute `(gather_idx, row_slot)` for this step, or None to skip capture.

    Pure numpy — unit-tested without torch/GPU. Handles DECODE, TARGET_VERIFY,
    EXTEND, and MIXED modes safely, skipping zero-length extend items (full
    prefix cache hits) rather than producing `-1` indices.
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
    if mode in ("EXTEND", "MIXED"):
        if not extend_lens or len(extend_lens) != n:
            return None
        lens = np.asarray(extend_lens, dtype=np.int64)
        ends = np.cumsum(lens) - 1
        valid = lens > 0
        if not np.any(valid):
            return None
        return ends[valid].astype(np.int64), slots[valid].copy()
    return None


# ------------------------------------------------------------------- buffers
class _Buffers:
    """Persistent device & pinned-host buffers shared with captured CUDA graphs."""

    idx: Any = None  # int64 [max_rows] (device)
    out: Any = None  # native model dtype [max_rows, H] (device)
    idx_host_ring: list[Any] = []  # 2 x pinned int64 [max_rows]
    idx_events: list[Any] = []  # 2 x cuda.Event
    idx_next: int = 0
    max_rows: int = 0
    rows_ring: list[Any] = []  # 2 x pinned native-dtype [max_rows, H]
    pos_ring: list[Any] = []  # 2 x pinned int64 [max_rows]
    events: list[Any] = []  # 2 x cuda.Event


_BUFFERS = _Buffers()
_MAX_ROWS = int(os.environ.get("POME_SGLANG_MAX_ROWS", "1024"))


def _lazy_buffers(yf: Any) -> bool:
    if _BUFFERS.idx is not None:
        return int(yf.shape[-1]) == int(_BUFFERS.out.shape[1])
    import torch

    hidden = int(yf.shape[-1])
    _BUFFERS.max_rows = _MAX_ROWS
    _BUFFERS.idx = torch.zeros(_MAX_ROWS, dtype=torch.int64, device=yf.device)
    _BUFFERS.out = torch.zeros(_MAX_ROWS, hidden, dtype=yf.dtype, device=yf.device)
    _BUFFERS.idx_host_ring = [
        torch.zeros(_MAX_ROWS, dtype=torch.int64, device="cpu", pin_memory=True) for _ in range(2)
    ]
    _BUFFERS.idx_events = [torch.cuda.Event() for _ in range(2)]
    _BUFFERS.rows_ring = [
        torch.zeros(_MAX_ROWS, hidden, dtype=yf.dtype, device="cpu", pin_memory=True)
        for _ in range(2)
    ]
    _BUFFERS.pos_ring = [
        torch.zeros(_MAX_ROWS, dtype=torch.int64, device="cpu", pin_memory=True) for _ in range(2)
    ]
    _BUFFERS.events = [torch.cuda.Event() for _ in range(2)]
    return True


def _is_primary_capture_rank(runner: Any) -> bool:
    if getattr(runner, "is_draft_worker", False):
        return False
    with suppress(Exception):
        if int(getattr(runner, "tp_rank", 0)) != 0:
            return False
    with suppress(Exception):
        pp_group = getattr(runner, "pp_group", None)
        if pp_group is not None and not bool(pp_group.is_last_rank):
            return False
    return True


def _snapshot(runner: Any, forward_batch: Any) -> None:
    _reset_step()
    if not _is_primary_capture_rank(runner):
        return
    rids = getattr(forward_batch, "pome_rids", None)
    host_slots = getattr(forward_batch, "pome_slots", None)
    if not rids or not host_slots:
        return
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
        return

    m = min(n, _BUFFERS.max_rows)
    flat_len = int(forward_batch.input_ids.shape[0])

    # Double-buffered pinned H2D ring prevents overlap-scheduler race
    h_slot = _BUFFERS.idx_next
    _BUFFERS.idx_next = (h_slot + 1) % len(_BUFFERS.idx_host_ring)
    _BUFFERS.idx_events[h_slot].synchronize()
    host_t = _BUFFERS.idx_host_ring[h_slot]
    host = host_t.numpy()
    host[:m] = gather_idx[:m]
    if m < _BUFFERS.max_rows:
        host[m:] = 0
    np.clip(host, 0, max(flat_len - 1, 0), out=host)
    _BUFFERS.idx.copy_(host_t, non_blocking=True)
    _BUFFERS.idx_events[h_slot].record()

    _STEP.slot_to_req = {int(s): str(r) for s, r in zip(slots.tolist(), rids, strict=False)}
    _STEP.row_slot = row_slot
    _STEP.n_logits = n
    _STEP.row_pos = None
    _STEP.positions_gpu = getattr(forward_batch, "positions", None)
    _STEP.capture = True
    _dbg("snapshot", mode=mode, rows=n, reqs=len(rids))


@dataclass
class _Staged:
    slot: int
    event: Any
    n: int
    step: _Step
    has_pos: bool


_STAGED: list[_Staged] = []
_STAGE_LOCK = threading.Lock()
_RING_NEXT = 0


def _tensor_to_f32_numpy(tensor_slice: Any) -> np.ndarray:
    return np.asarray(tensor_slice.float().numpy(), dtype=np.float32).copy()


def _collect_staged(block: bool = False) -> None:
    with _STAGE_LOCK:
        remaining: list[_Staged] = []
        for staged in _STAGED:
            if block:
                staged.event.synchronize()
            elif not staged.event.query():
                remaining.append(staged)
                continue
            rows = _tensor_to_f32_numpy(_BUFFERS.rows_ring[staged.slot][: staged.n])
            if staged.has_pos:
                staged.step.row_pos = (
                    _BUFFERS.pos_ring[staged.slot][: staged.n].numpy().copy()
                )
            else:
                staged.step.row_pos = None
            _dbg("drain", rows=staged.n)
            _ingest_rows(rows, staged.step)
        _STAGED[:] = remaining


def _drain() -> None:
    global _RING_NEXT  # noqa: PLW0603
    try:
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
                rows = _tensor_to_f32_numpy(_BUFFERS.rows_ring[slot][: staged.n])
                if staged.has_pos:
                    staged.step.row_pos = (
                        _BUFFERS.pos_ring[slot][: staged.n].numpy().copy()
                    )
                else:
                    staged.step.row_pos = None
                _ingest_rows(rows, staged.step)

            has_pos = False
            if _STEP.positions_gpu is not None:
                with suppress(Exception):
                    pos_sel = _STEP.positions_gpu[_BUFFERS.idx[:n]]
                    _BUFFERS.pos_ring[slot][:n].copy_(pos_sel[:n], non_blocking=True)
                    has_pos = True

            # Native-dtype async D2H copy (no implicit GPU fp32 cast allocation)
            _BUFFERS.rows_ring[slot][:n].copy_(_BUFFERS.out[:n], non_blocking=True)
            event = _BUFFERS.events[slot]
            event.record()
            meta = _Step(
                slot_to_req=_STEP.slot_to_req,
                n_logits=n,
                row_slot=_STEP.row_slot,
            )
            _STAGED.append(_Staged(slot=slot, event=event, n=n, step=meta, has_pos=has_pos))
    finally:
        _reset_step()


# -------------------------------------------------------------------- patches
def _extract_reqs_meta(reqs: Any) -> tuple[list[str], list[int]]:
    rids: list[str] = []
    slots: list[int] = []
    for r in reqs:
        idx = getattr(r, "req_pool_idx", None)
        if idx is None:
            continue
        rids.append(str(r.rid))
        slots.append(int(idx))
    return rids, slots


def _patch_model_runner() -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    original = ModelRunner.forward
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            _snapshot(self, forward_batch)
        except Exception as exc:  # noqa: BLE001
            _reset_step()
            _dbg("snapshot_error", error=str(exc)[:120])
        out = original(self, forward_batch, *args, **kwargs)
        try:
            _drain()
        except Exception as exc:  # noqa: BLE001
            _reset_step()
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
        if hidden_states is not None:
            yf = hidden_states
            if yf.dim() == 3:
                yf = yf.reshape(-1, yf.shape[-1])
            if _lazy_buffers(yf):
                m = min(_BUFFERS.max_rows, int(yf.shape[0]))
                if m > 0:
                    idx = _BUFFERS.idx[:m].clamp(min=0, max=yf.shape[0] - 1)
                    if yf.dtype == _BUFFERS.out.dtype:
                        torch.index_select(yf, 0, idx, out=_BUFFERS.out[:m])
                    else:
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
                _STORE.record_prompt(str(recv_req.rid), list(ids))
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
            rids, slots = _extract_reqs_meta(self.reqs)
            mwb.pome_rids = rids
            mwb.pome_slots = slots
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
                reqs = getattr(batch, "reqs", None)
                if reqs is not None:
                    rids, slots = _extract_reqs_meta(reqs)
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
    """Apply all patches inside every SGLang model-loading process."""
    global _PATCHED  # noqa: PLW0603
    if _PATCHED:
        return
    if os.environ.get("POME_DISABLE") == "1":
        return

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
    _STORE.start_sweeper(_collect_staged)
    _PATCHED = True
