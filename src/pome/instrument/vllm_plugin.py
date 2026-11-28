"""vLLM general plugin: PoME capture, loaded in ALL vLLM processes.

Capture design (v0.4, CUDA-graph safe, no engine config changes):

- The norm output rows selected by the engine's own `logits_indices` are
  gathered INSIDE the (possibly captured) forward into persistent device
  buffers: `out_buf[:M] = y_flat[idx_buf[:M]]`. Graph capture records tensor
  ADDRESSES, so the gather replays with whatever indices the buffer holds.
- Per step, in eager wrappers: `prepare_inputs` snapshot copies the step's
  `logits_indices` into `idx_buf`; `execute_model` post-hook copies the
  gathered rows to CPU and ingests them with the engine's attribution
  (expanded_idx_mapping under speculative decoding, req-order otherwise).
- Works identically under enforce_eager and FULL/piecewise CUDA graphs, so
  the verified lane needs NO engine configuration changes.

Rows are keyed by absolute position; under speculative decoding a position
may be computed more than once (rejected draft tail recomputed by the next
verify pass) — the LAST occurrence carries the context that produced the
actual transcript.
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
_REGISTERED = False
_PATCHED = False
_DEBUG = os.environ.get("POME_DEBUG", "") == "1"
_PROFILE = os.environ.get("POME_PROFILE") == "1"
_PROF: dict[str, float] = {"snapshot": 0.0, "drain": 0.0, "collect": 0.0, "ingest": 0.0, "steps": 0}


def _prof_add(key: str, dt: float) -> None:
    _PROF[key] += dt


def _prof_tick() -> None:
    _PROF["steps"] += 1
    if _PROF["steps"] % 500 == 0:
        n = _PROF["steps"]
        parts = " ".join(f"{k}={v / n * 1e6:.0f}us" for k, v in _PROF.items() if k != "steps")
        print(f"[pome-prof] steps={n} per-step: {parts}", flush=True)


def _dbg(event: str, **kw: Any) -> None:
    if not _DEBUG:
        return
    import json

    with open(os.environ.get("POME_DEBUG_LOG", "/tmp/pome_debug.jsonl"), "a") as fh:
        fh.write(json.dumps({"event": event, **kw}) + "\n")


@dataclass
class _Step:
    req_ids: list[str] = field(default_factory=list)
    slot_to_req: dict[int, str] = field(default_factory=dict)
    n_logits: int = 0
    row_slot: np.ndarray | None = None  # logits row -> persistent slot
    row_pos: np.ndarray | None = None  # logits row -> absolute position
    spec: bool = False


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
        # unique tmp name: async flushes may race on the same stream
        n = next(_TMP_COUNTER)
        tmp = _CAPTURE_DIR / f".{self.prompt_hash}.{n}.tmp.npy"
        np.save(tmp, np.stack(self.sorted_rows()))
        tmp.replace(_CAPTURE_DIR / f"{self.prompt_hash}.npy")
        if self.req_id:
            # request-unique name: concurrent identical prompts must not
            # overwrite each other's captures (the provider prefers this file)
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
    """Flushes stream tails and collects staged D2H reads. Per-add flushes
    are throttled (every 4th row), so the last rows of a finished request —
    whose engine went idle and will never run another step — are persisted
    here within ~0.5s."""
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
        if stream.prompt_hash is not None and stream.adds % 4 == 0:
            _flush_async(stream)


class _Buffers:
    """Persistent device buffers shared with the captured graph."""

    idx: Any = None  # int64 [max_rows] (device)
    out: Any = None  # float32 [max_rows, H] (device)
    idx_host: Any = None  # pinned int64 [max_rows]
    max_rows: int = 0
    # pipelined D2H: a ring of pinned slots + events. Step N's copies are
    # enqueued async (stream-ordered before step N+1's gather, so no race)
    # and READ at step N+1 — no torch.cuda.synchronize on the hot path.
    rows_ring: list = []  # 2 x pinned [max_rows, H]
    pos_ring: list = []  # 2 x pinned [max_rows]
    events: list = []  # 2 x cuda.Event


_BUFFERS = _Buffers()


def _ensure_buffers(max_rows: int, hidden: int) -> None:
    if _BUFFERS.idx is not None:
        return
    import torch

    _BUFFERS.max_rows = max_rows
    _BUFFERS.idx = torch.zeros(max_rows, dtype=torch.int64, device="cuda")
    _BUFFERS.out = torch.zeros(max_rows, hidden, dtype=torch.float32, device="cuda")
    _BUFFERS.idx_host = torch.zeros(max_rows, dtype=torch.int64, device="cpu", pin_memory=True)
    for _ in range(2):
        _BUFFERS.rows_ring.append(
            torch.zeros(max_rows, hidden, dtype=torch.float32, device="cpu", pin_memory=True)
        )
        _BUFFERS.pos_ring.append(
            torch.zeros(max_rows, dtype=torch.int64, device="cpu", pin_memory=True)
        )
        _BUFFERS.events.append(torch.cuda.Event())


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


def _patch_scheduler() -> None:
    Scheduler = None
    for path in ("vllm.v1.core.sched.scheduler", "vllm.v1.core.scheduler"):
        try:
            module = __import__(path, fromlist=["Scheduler"])
            Scheduler = getattr(module, "Scheduler", None)
        except ImportError:
            continue
        if Scheduler is not None:
            break
    if Scheduler is None:
        return
    original = Scheduler.add_request
    if getattr(original, "_pome_patched", False):
        return

    def wrapped(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        with suppress(Exception):
            _PROMPTS[str(request.request_id)] = list(request.prompt_token_ids)
        return original(self, request, *args, **kwargs)

    wrapped._pome_patched = True  # type: ignore[attr-defined]
    Scheduler.add_request = wrapped


def _snapshot(runner: Any, input_batch: Any) -> None:
    def _np(x: Any) -> np.ndarray:
        if hasattr(x, "cpu"):
            x = x.cpu()
        if hasattr(x, "numpy"):
            x = x.numpy()
        return np.asarray(x)

    req_ids = list(input_batch.req_ids)
    idx_mapping = _np(input_batch.idx_mapping_np).reshape(-1)
    slot_to_req = {int(slot): req_ids[i] for i, slot in enumerate(idx_mapping.tolist())}
    # shape only — never materialize this tensor on the host (it lives on GPU)
    n_logits = int(input_batch.logits_indices.shape[0])

    spec = getattr(input_batch, "num_draft_tokens_per_req", None) is not None
    if spec:
        import torch
        from vllm.v1.worker.gpu.input_batch import expand_idx_mapping

        idx_mapping_t = torch.as_tensor(np.asarray(input_batch.idx_mapping_np), device="cuda")
        decode_query_len = int(getattr(runner, "decode_query_len", 1))
        expanded, _local = expand_idx_mapping(
            idx_mapping_t, n_logits, input_batch.cu_num_logits, decode_query_len
        )
        row_slot = _np(expanded).reshape(-1)
    else:
        row_slot = idx_mapping

    # push this step's row indices into the shared buffer. logits_indices is
    # a device tensor: copy it device-to-device and NEVER round-trip through
    # the host — a .cpu() here syncs the engine thread on the in-flight
    # forward and stalls the pipeline (measured ~13ms/step at c=8 on 8B).
    if _BUFFERS.idx is not None and n_logits > 0:
        import torch

        n = min(n_logits, _BUFFERS.max_rows)
        li = input_batch.logits_indices
        if isinstance(li, torch.Tensor) and li.is_cuda:
            _BUFFERS.idx[:n].copy_(li[:n], non_blocking=True)
            if n < _BUFFERS.max_rows:
                # captured gather replays all max_rows entries; a stale index
                # could exceed this step's token count, 0 is always in-bounds
                _BUFFERS.idx[n:].zero_()
        else:
            n = min(n, len(li))
            flat_len = int(input_batch.input_ids.shape[0])  # python metadata, no sync
            host = _BUFFERS.idx_host.numpy()
            host[:n] = li[:n]
            if n < _BUFFERS.max_rows:
                host[n:] = 0
            np.clip(host, 0, max(flat_len - 1, 0), out=host)
            _BUFFERS.idx.copy_(_BUFFERS.idx_host, non_blocking=True)

    _STEP.req_ids = req_ids
    _STEP.slot_to_req = slot_to_req
    _STEP.n_logits = n_logits
    _STEP.row_slot = row_slot
    _STEP.spec = spec
    _STEP.li_gpu = input_batch.logits_indices
    _STEP.positions_gpu = input_batch.positions


def _collect_staged(block: bool = False) -> None:
    """Ingest staged steps whose copies completed. Non-blocking on the hot
    path (a full engine step has passed, so the event is long done); the
    sweeper calls this too, so a request's tail lands even when the engine
    goes idle right after its last step."""
    with _STAGE_LOCK:
        remaining: list[_Staged] = []
        for staged in _STAGED:
            done = True
            if block:
                staged.event.synchronize()
            else:
                done = bool(staged.event.query())
            if not done:
                remaining.append(staged)
                continue
            rows = _BUFFERS.rows_ring[staged.slot].numpy()[: staged.n].copy()
            staged.step.row_pos = _BUFFERS.pos_ring[staged.slot].numpy()[: staged.n].copy()
            _dbg("drain", rows=staged.n, spec=staged.step.spec)
            if _PROFILE:
                import time

                t0 = time.perf_counter()
                _ingest_rows(rows, staged.step)
                _prof_add("ingest", time.perf_counter() - t0)
            else:
                _ingest_rows(rows, staged.step)
        _STAGED[:] = remaining


def _drain() -> None:
    """Stage this step's rows/positions for async D2H; ingest the previous
    step's stage. No device-wide sync on the hot path."""
    global _RING_NEXT  # noqa: PLW0603
    if _PROFILE:
        import time

        t0 = time.perf_counter()
        _collect_staged(block=False)
        _prof_add("collect", time.perf_counter() - t0)
    else:
        _collect_staged(block=False)
    if _BUFFERS.out is None or _STEP.n_logits == 0 or _STEP.row_slot is None:
        return
    n = min(_STEP.n_logits, _BUFFERS.max_rows, len(_STEP.row_slot))
    if n <= 0:
        return
    with _STAGE_LOCK:
        slot = _RING_NEXT
        _RING_NEXT = (_RING_NEXT + 1) % len(_BUFFERS.rows_ring)
        # a slot is reused only two steps later; if its previous stage is
        # somehow still pending, drain it first (blocking is fine — ancient)
        for staged in [s for s in _STAGED if s.slot == slot]:
            _STAGED.remove(staged)
            staged.event.synchronize()
            rows = _BUFFERS.rows_ring[slot].numpy()[: staged.n].copy()
            staged.step.row_pos = _BUFFERS.pos_ring[slot].numpy()[: staged.n].copy()
            _ingest_rows(rows, staged.step)
        with suppress(Exception):
            pos_sel = _STEP.positions_gpu[_STEP.li_gpu[: _STEP.n_logits]]
            _BUFFERS.pos_ring[slot][:n].copy_(pos_sel[:n], non_blocking=True)
        _BUFFERS.rows_ring[slot][:n].copy_(_BUFFERS.out[:n], non_blocking=True)
        event = _BUFFERS.events[slot]
        event.record()
        meta = _Step(
            req_ids=_STEP.req_ids,
            slot_to_req=_STEP.slot_to_req,
            n_logits=n,
            row_slot=_STEP.row_slot,
            spec=_STEP.spec,
        )
        _STAGED.append(_Staged(slot=slot, event=event, n=n, step=meta))


def _patch_model_runner() -> None:
    global _PATCHED  # noqa: PLW0603
    if _PATCHED:
        return
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except ImportError:
        return
    original_prep = GPUModelRunner.prepare_inputs
    original_exec = GPUModelRunner.execute_model

    def wrapped_prep(self: Any, *args: Any, **kwargs: Any) -> Any:
        input_batch = original_prep(self, *args, **kwargs)
        try:
            if _PROFILE:
                import time

                t0 = time.perf_counter()
                _snapshot(self, input_batch)
                _prof_add("snapshot", time.perf_counter() - t0)
            else:
                _snapshot(self, input_batch)
        except Exception as exc:  # noqa: BLE001
            _dbg("snapshot_error", error=str(exc)[:120])
        return input_batch

    def wrapped_exec(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = original_exec(self, *args, **kwargs)
        try:
            if _PROFILE:
                import time

                t0 = time.perf_counter()
                _drain()
                _prof_add("drain", time.perf_counter() - t0)
                _prof_tick()
            else:
                _drain()
        except Exception as exc:  # noqa: BLE001
            _dbg("drain_error", error=str(exc)[:120])
        return out

    GPUModelRunner.prepare_inputs = wrapped_prep
    GPUModelRunner.execute_model = wrapped_exec
    _patch_scheduler()
    _PATCHED = True


def _make_wrapper(base_cls: type) -> type:
    class PoMEWrapper(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            max_seqs = 8
            with suppress(Exception):
                max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
            hidden = 0
            with suppress(Exception):
                hidden = int(vllm_config.model_config.hf_config.hidden_size)
            if hidden > 0:
                _ensure_buffers(max_seqs * 16 + 16, hidden)
            self._pome_install_norm_gather()

        def _pome_install_norm_gather(self) -> None:
            norm = self.model.norm
            orig_forward = norm.forward

            def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
                y = orig_forward(*args, **kwargs)
                if _BUFFERS.idx is None:
                    return y
                yf = y[0] if isinstance(y, tuple) else y
                if yf.dim() == 3:
                    yf = yf.reshape(-1, yf.shape[-1])
                m = min(_BUFFERS.max_rows, yf.shape[0])
                if m > 0:
                    # device clamp with a COMPILE-TIME-STATIC bound: torch.compile
                    # traces this forward, and during piecewise CUDA-graph capture
                    # the bucket shape is smaller than indices left by a previous
                    # (larger) step — the clamp keeps the gathered indices in
                    # bounds inside every compiled/captured variant
                    idx = _BUFFERS.idx[:m].clamp(max=yf.shape[0] - 1)
                    torch.index_select(yf, 0, idx, out=_BUFFERS.out[:m])
                return y

            norm.forward = wrapped_forward

    PoMEWrapper.__name__ = f"PoME{base_cls.__name__}"
    return PoMEWrapper


def register() -> None:
    """Entry point for vllm.general_plugins: wrap known architectures."""
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED:
        return
    _REGISTERED = True
    if os.environ.get("POME_DISABLE") == "1":
        return  # provider opted out (e.g. the cheap backend in multi-model rigs)
    from vllm.model_executor.models.registry import ModelRegistry

    candidates = [
        ("vllm.model_executor.models.qwen3", "Qwen3ForCausalLM"),
        ("vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"),
        ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
    ]
    import importlib

    registered = False
    for module_name, cls_name in candidates:
        try:
            module = importlib.import_module(module_name)
            base_cls = getattr(module, cls_name)
        except (ImportError, AttributeError):
            continue
        ModelRegistry.register_model(f"PoME{cls_name}", _make_wrapper(base_cls))
        registered = True
    if registered:
        _patch_model_runner()


try:
    import torch
except ImportError:  # pragma: no cover - plugin only loads where vllm lives
    torch = None  # type: ignore[assignment]
