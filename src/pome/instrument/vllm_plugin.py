"""vLLM general plugin: PoME activation capture for vLLM V1 (MRV2 and MRV1).

Opt-in design: set `POME_ENABLE=1` (automatically set by `pome.instrument.vllm_server`)
so installing the package never silently patches unrelated vLLM processes.

Capture design (v0.5, CUDA-graph safe, continuous-batching & chunked-prefill safe):
- Final RMSNorm rows selected by `logits_indices` are gathered inside the
  (possibly CUDA-graph-captured) forward into persistent device buffers matching
  the model's native dtype (`bf16`/`fp16`).
- `logits_indices` are copied device-to-device (or via a double-buffered pinned
  H2D ring if on host) — zero per-step `.cpu()` stalls.
- Asynchronous D2H copies use a 2-slot pinned ring in native dtype with
  `cuda.Event` pipelining; `_STEP` is cleared on drain and per-slot `has_pos`
  prevents stale position reads.
- Intermediate chunked-prefill rows (`pos < prompt_len - 1`) are filtered out
  in `CaptureStore`, keeping generation-step attribution aligned.
- Guards `tp_rank == 0`, `is_last_pp_rank`, and `not is_draft_worker` prevent
  multi-GPU corruption and speculative-draft buffer clobbering.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pome.instrument._capture_store import CaptureStore, CaptureStream, prompt_hash

_LOG = logging.getLogger("pome.vllm_plugin")

_STORE = CaptureStore(
    capture_dir=Path(os.environ.get("POME_CAPTURE_DIR", "/tmp/pome_capture")),
    flush_every=int(os.environ.get("POME_FLUSH_EVERY", "32")),
)

# Compatibility aliases for tests and diagnostics
_CAPTURE_DIR = _STORE.capture_dir
_STREAMS = _STORE._streams
_PROMPTS = _STORE._prompts
_Stream = CaptureStream
_prompt_hash = prompt_hash

_REGISTERED = False
_PATCHED = False
_DEBUG = os.environ.get("POME_DEBUG", "") == "1"
_PROFILE = os.environ.get("POME_PROFILE") == "1"
_PROF: dict[str, float] = {
    "snapshot": 0.0,
    "drain": 0.0,
    "collect": 0.0,
    "ingest": 0.0,
    "steps": 0.0,
}

_DEFAULT_ARCHITECTURES: list[tuple[str, str]] = [
    ("vllm.model_executor.models.qwen3", "Qwen3ForCausalLM"),
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeForCausalLM"),
    ("vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"),
    ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeForCausalLM"),
    ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
    ("vllm.model_executor.models.mistral", "MistralForCausalLM"),
    ("vllm.model_executor.models.mixtral", "MixtralForCausalLM"),
    ("vllm.model_executor.models.olmo2", "Olmo2ForCausalLM"),
    ("vllm.model_executor.models.gemma2", "Gemma2ForCausalLM"),
    ("vllm.model_executor.models.gemma3", "Gemma3ForCausalLM"),
    ("vllm.model_executor.models.deepseek_v2", "DeepseekV2ForCausalLM"),
    ("vllm.model_executor.models.deepseek_v3", "DeepseekV3ForCausalLM"),
    ("vllm.model_executor.models.phi3", "Phi3ForCausalLM"),
    ("vllm.model_executor.models.granite", "GraniteForCausalLM"),
    ("vllm.model_executor.models.falcon_h1", "FalconH1ForCausalLM"),
    ("vllm.model_executor.models.jamba", "JambaForCausalLM"),
    ("vllm.model_executor.models.bamba", "BambaForCausalLM"),
]


def _prof_add(key: str, dt: float) -> None:
    _PROF[key] += dt


def _prof_tick() -> None:
    _PROF["steps"] += 1.0
    n = int(_PROF["steps"])
    if n % 500 == 0:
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
    row_slot: np.ndarray | None = None
    row_pos: np.ndarray | None = None
    spec: bool = False
    li_gpu: Any = None
    positions_gpu: Any = None
    active: bool = False


_STEP = _Step()


def _reset_step() -> None:
    _STEP.req_ids = []
    _STEP.slot_to_req = {}
    _STEP.n_logits = 0
    _STEP.row_slot = None
    _STEP.row_pos = None
    _STEP.spec = False
    _STEP.li_gpu = None
    _STEP.positions_gpu = None
    _STEP.active = False


def _ingest_rows(rows: np.ndarray, step: _Step) -> None:
    if step.row_slot is None:
        return
    positions = step.row_pos.tolist() if step.row_pos is not None else [None] * len(step.row_slot)
    for i in range(min(len(step.row_slot), len(rows))):
        req_id = step.slot_to_req.get(int(step.row_slot[i]))
        if req_id is None:
            continue
        raw_pos = positions[i] if i < len(positions) else None
        pos = int(raw_pos) if raw_pos is not None else None
        _STORE.ingest_row(req_id, rows[i], pos)


class _Buffers:
    """Persistent device & pinned-host buffers shared with captured CUDA graphs."""

    idx: Any = None  # int64 [max_rows] (device)
    out: Any = None  # model dtype [max_rows, H] (device)
    idx_host_ring: list[Any] = []  # 2 x pinned int64 [max_rows] (double-buffered H2D)
    idx_events: list[Any] = []  # 2 x cuda.Event for safe idx_host_ring reuse
    idx_next: int = 0
    max_rows: int = 0
    hidden: int = 0
    device_index: int = 0
    rows_ring: list[Any] = []  # 2 x pinned native-dtype [max_rows, H]
    pos_ring: list[Any] = []  # 2 x pinned int64 [max_rows]
    events: list[Any] = []  # 2 x cuda.Event


_BUFFERS = _Buffers()


def _ensure_buffers(max_rows: int, hidden: int, dtype: Any = None, device: Any = None) -> bool:
    import torch

    if _BUFFERS.idx is not None:
        return int(_BUFFERS.hidden) == int(hidden)

    dev = device if device is not None else torch.device("cuda")
    dt = dtype if dtype is not None else torch.bfloat16
    _BUFFERS.max_rows = max_rows
    _BUFFERS.hidden = hidden
    _BUFFERS.device_index = dev.index if getattr(dev, "index", None) is not None else 0
    _BUFFERS.idx = torch.zeros(max_rows, dtype=torch.int64, device=dev)
    _BUFFERS.out = torch.zeros(max_rows, hidden, dtype=dt, device=dev)
    _BUFFERS.idx_host_ring = [
        torch.zeros(max_rows, dtype=torch.int64, device="cpu", pin_memory=True) for _ in range(2)
    ]
    _BUFFERS.idx_events = [torch.cuda.Event() for _ in range(2)]
    _BUFFERS.rows_ring = [
        torch.zeros(max_rows, hidden, dtype=dt, device="cpu", pin_memory=True) for _ in range(2)
    ]
    _BUFFERS.pos_ring = [
        torch.zeros(max_rows, dtype=torch.int64, device="cpu", pin_memory=True) for _ in range(2)
    ]
    _BUFFERS.events = [torch.cuda.Event() for _ in range(2)]
    return True


@dataclass
class _Staged:
    """One in-flight D2H stage: a past step's rows, read when its event fires."""

    slot: int
    event: Any
    n: int
    step: _Step
    has_pos: bool


_STAGED: list[_Staged] = []
_STAGE_LOCK = threading.Lock()
_RING_NEXT = 0


def _is_primary_capture_rank(runner: Any) -> bool:
    if getattr(runner, "is_draft_worker", False):
        return False
    # Only capture on TP rank 0 and the last PP stage to avoid multi-GPU file corruption
    with suppress(Exception):
        from vllm.distributed import (
            get_pp_group,
            get_tensor_model_parallel_rank,
        )

        if int(get_tensor_model_parallel_rank()) != 0:
            return False
        if not bool(get_pp_group().is_last_rank):
            return False
    return True


def _patch_scheduler() -> None:
    scheduler_cls = None
    for path in ("vllm.v1.core.sched.scheduler", "vllm.v1.core.scheduler"):
        try:
            module = importlib.import_module(path)
            scheduler_cls = getattr(module, "Scheduler", None)
        except ImportError:
            continue
        if scheduler_cls is not None:
            break
    if scheduler_cls is None:
        return

    original_add = getattr(scheduler_cls, "add_request", None)
    if original_add is not None and not getattr(original_add, "_pome_patched", False):

        def wrapped_add(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            with suppress(Exception):
                _STORE.record_prompt(str(request.request_id), list(request.prompt_token_ids))
            return original_add(self, request, *args, **kwargs)

        wrapped_add._pome_patched = True  # type: ignore[attr-defined]
        scheduler_cls.add_request = wrapped_add

    for finish_attr in ("finish_requests", "abort_requests"):
        orig_fin = getattr(scheduler_cls, finish_attr, None)
        if orig_fin is not None and not getattr(orig_fin, "_pome_patched", False):

            def _make_finish(fn: Any) -> Any:
                def wrapped_finish(self: Any, request_ids: Any, *args: Any, **kwargs: Any) -> Any:
                    with suppress(Exception):
                        ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
                        for rid in ids:
                            _STORE.mark_finished(str(rid))
                    return fn(self, request_ids, *args, **kwargs)

                wrapped_finish._pome_patched = True  # type: ignore[attr-defined]
                return wrapped_finish

            setattr(scheduler_cls, finish_attr, _make_finish(orig_fin))


def _resolve_row_slots(
    runner: Any,
    input_batch: Any,
    idx_mapping: np.ndarray,
    n_logits: int,
) -> tuple[np.ndarray, bool]:
    """Map each logits row to its persistent request slot without forcing host syncs
    on the non-spec path."""
    spec = getattr(input_batch, "num_draft_tokens_per_req", None) is not None
    if spec:
        cu_np = getattr(input_batch, "cu_num_logits_np", None)
        if cu_np is not None:
            counts = np.diff(np.asarray(cu_np, dtype=np.int64))
            if int(counts.sum()) == n_logits and len(counts) == len(idx_mapping):
                return np.repeat(idx_mapping, counts), True
        # Fallback to GPU expand_idx_mapping only if host cumulative counts are unavailable
        import torch
        from vllm.v1.worker.gpu.input_batch import expand_idx_mapping

        idx_mapping_t = torch.as_tensor(idx_mapping, device=_BUFFERS.idx.device)
        decode_query_len = int(getattr(runner, "decode_query_len", 1))
        expanded, _local = expand_idx_mapping(
            idx_mapping_t, n_logits, input_batch.cu_num_logits, decode_query_len
        )
        return np.asarray(expanded.cpu().numpy()).reshape(-1), True

    # Non-spec: check if host cu_num_logits_np / num_scheduled_tokens exists
    if len(idx_mapping) == n_logits:
        return idx_mapping, False
    cu_np = getattr(input_batch, "cu_num_logits_np", None)
    if cu_np is not None:
        counts = np.diff(np.asarray(cu_np, dtype=np.int64))
        if int(counts.sum()) == n_logits and len(counts) == len(idx_mapping):
            return np.repeat(idx_mapping, counts), False
    cu_dev = getattr(input_batch, "cu_num_logits", None)
    if cu_dev is not None and _BUFFERS is not None:
        import torch
        from vllm.v1.worker.gpu.input_batch import expand_idx_mapping

        idx_mapping_t = torch.as_tensor(idx_mapping, device=_BUFFERS.idx.device)
        decode_query_len = int(getattr(runner, "decode_query_len", 1))
        expanded, _local = expand_idx_mapping(idx_mapping_t, n_logits, cu_dev, decode_query_len)
        return np.asarray(expanded.cpu().numpy()).reshape(-1), False
    return idx_mapping[:n_logits], False


def _snapshot(runner: Any, input_batch: Any) -> None:
    _reset_step()
    if not _is_primary_capture_rank(runner):
        return

    req_ids = [str(r) for r in getattr(input_batch, "req_ids", [])]
    if not req_ids:
        return

    raw_mapping = getattr(input_batch, "idx_mapping_np", None)
    if raw_mapping is None:
        # Legacy V1 MRV1 fallback: dense slot indexing 0..len(req_ids)-1
        idx_mapping = np.arange(len(req_ids), dtype=np.int64)
    else:
        idx_mapping = np.asarray(raw_mapping, dtype=np.int64).reshape(-1)

    slot_to_req = {
        int(slot): req_ids[i] for i, slot in enumerate(idx_mapping.tolist()) if i < len(req_ids)
    }

    li = getattr(input_batch, "logits_indices", None)
    if li is None:
        return
    n_logits = int(li.shape[0])
    if n_logits <= 0:
        return

    row_slot, spec = _resolve_row_slots(runner, input_batch, idx_mapping, n_logits)

    if _BUFFERS.idx is not None:
        import torch

        n = min(n_logits, _BUFFERS.max_rows)
        if n_logits > _BUFFERS.max_rows:
            _LOG.warning(
                "PoME capture buffer truncated: n_logits=%d > max_rows=%d",
                n_logits,
                _BUFFERS.max_rows,
            )
        if isinstance(li, torch.Tensor) and li.is_cuda:
            _BUFFERS.idx[:n].copy_(li[:n], non_blocking=True)
            if n < _BUFFERS.max_rows:
                _BUFFERS.idx[n:].zero_()
        else:
            # Double-buffered pinned H2D ring: sync only if this slot's previous DMA is in flight
            slot = _BUFFERS.idx_next
            _BUFFERS.idx_next = (slot + 1) % len(_BUFFERS.idx_host_ring)
            _BUFFERS.idx_events[slot].synchronize()
            host_t = _BUFFERS.idx_host_ring[slot]
            host = host_t.numpy()
            n_copy = min(n, len(li))
            flat_len = int(input_batch.input_ids.shape[0])
            host[:n_copy] = np.asarray(li[:n_copy], dtype=np.int64)
            if n_copy < _BUFFERS.max_rows:
                host[n_copy:] = 0
            np.clip(host, 0, max(flat_len - 1, 0), out=host)
            _BUFFERS.idx.copy_(host_t, non_blocking=True)
            _BUFFERS.idx_events[slot].record()

    _STEP.req_ids = req_ids
    _STEP.slot_to_req = slot_to_req
    _STEP.n_logits = n_logits
    _STEP.row_slot = row_slot
    _STEP.spec = spec
    _STEP.li_gpu = li
    _STEP.positions_gpu = getattr(input_batch, "positions", None)
    _STEP.active = True


def _tensor_to_f32_numpy(tensor_slice: Any) -> np.ndarray:
    return np.asarray(tensor_slice.float().numpy(), dtype=np.float32).copy()


def _collect_staged(block: bool = False) -> None:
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
            rows = _tensor_to_f32_numpy(_BUFFERS.rows_ring[staged.slot][: staged.n])
            if staged.has_pos:
                staged.step.row_pos = _BUFFERS.pos_ring[staged.slot][: staged.n].numpy().copy()
            else:
                staged.step.row_pos = None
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
    """Stage this step's rows/positions for async D2H; ingest prior step's stage."""
    global _RING_NEXT  # noqa: PLW0603
    try:
        if _PROFILE:
            import time

            t0 = time.perf_counter()
            _collect_staged(block=False)
            _prof_add("collect", time.perf_counter() - t0)
        else:
            _collect_staged(block=False)

        if (
            not _STEP.active
            or _BUFFERS.out is None
            or _STEP.n_logits == 0
            or _STEP.row_slot is None
        ):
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
                    staged.step.row_pos = _BUFFERS.pos_ring[slot][: staged.n].numpy().copy()
                else:
                    staged.step.row_pos = None
                _ingest_rows(rows, staged.step)

            has_pos = False
            if _STEP.positions_gpu is not None and _STEP.li_gpu is not None:
                with suppress(Exception):
                    pos_sel = _STEP.positions_gpu[_BUFFERS.idx[:n]]
                    _BUFFERS.pos_ring[slot][:n].copy_(pos_sel[:n], non_blocking=True)
                    has_pos = True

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
            _STAGED.append(_Staged(slot=slot, event=event, n=n, step=meta, has_pos=has_pos))
    finally:
        # Always reset _STEP so dummy/profile/failed steps never re-ingest stale metadata
        _reset_step()


def _find_model_runner_cls() -> type[Any] | None:
    """Resolve GPUModelRunner across vLLM MRV2 (0.25+ default) and MRV1 (0.8-0.24)."""
    for mod_path in (
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.worker.gpu_model_runner",
    ):
        try:
            mod = importlib.import_module(mod_path)
            cls: type[Any] | None = getattr(mod, "GPUModelRunner", None)
            if isinstance(cls, type):
                return cls
        except ImportError:
            continue
    return None


def _patch_model_runner() -> None:
    global _PATCHED  # noqa: PLW0603
    if _PATCHED:
        return
    runner_cls = _find_model_runner_cls()
    if runner_cls is None:
        _LOG.warning(
            "PoME vLLM plugin could not find GPUModelRunner (checked MRV2 and MRV1 paths); "
            "capture disabled"
        )
        return

    original_prep = getattr(runner_cls, "prepare_inputs", None)
    original_exec = getattr(runner_cls, "execute_model", None)
    if original_prep is None or original_exec is None:
        _LOG.warning("GPUModelRunner missing prepare_inputs/execute_model; capture disabled")
        return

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
            _reset_step()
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
            _reset_step()
            _dbg("drain_error", error=str(exc)[:120])
        return out

    runner_cls.prepare_inputs = wrapped_prep
    runner_cls.execute_model = wrapped_exec
    _patch_scheduler()
    _STORE.start_sweeper(_collect_staged)
    _PATCHED = True


_PRIMARY_CLAIMED = False


def _make_wrapper(base_cls: type[Any]) -> type[Any]:
    class PoMEWrapper(base_cls):  # type: ignore[misc]
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            global _PRIMARY_CLAIMED  # noqa: PLW0603
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            if _PRIMARY_CLAIMED or "draft" in prefix.lower():
                self._pome_is_target = False
                return
            _PRIMARY_CLAIMED = True
            self._pome_is_target = True
            max_seqs = 64
            with suppress(Exception):
                max_seqs = max(8, int(vllm_config.scheduler_config.max_num_seqs))
            self._pome_max_rows = max_seqs * 16 + 16
            # Eagerly pre-allocate persistent device & pinned-host buffers OUTSIDE
            # torch.compile / CUDA-graph capture so forward() executes only pure
            # CUDA ops on fixed-address device buffers (compatible with vLLM 0.34+
            # Piecewise & Full CUDA graphs and AOT torch.compile caching).
            with suppress(Exception):
                hidden = int(vllm_config.model_config.get_hidden_size())
                first_param = next(self.parameters(), None)
                if first_param is not None and first_param.is_cuda:
                    _ensure_buffers(
                        self._pome_max_rows,
                        hidden,
                        dtype=first_param.dtype,
                        device=first_param.device,
                    )

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            y = super().forward(*args, **kwargs)
            if not getattr(self, "_pome_is_target", False):
                return y
            yf = y[0] if isinstance(y, tuple) else y
            if not isinstance(yf, torch.Tensor) or yf.dim() < 2 or not yf.is_cuda:
                return y
            if yf.dim() == 3:
                yf = yf.reshape(-1, yf.shape[-1])
            if _BUFFERS.idx is None:
                if not _ensure_buffers(
                    self._pome_max_rows, int(yf.shape[-1]), dtype=yf.dtype, device=yf.device
                ):
                    return y
            elif int(_BUFFERS.hidden) != int(yf.shape[-1]):
                return y
            m = min(_BUFFERS.max_rows, int(yf.shape[0]))
            if m > 0:
                idx = _BUFFERS.idx[:m].clamp(min=0, max=yf.shape[0] - 1)
                if yf.dtype == _BUFFERS.out.dtype:
                    torch.index_select(yf, 0, idx, out=_BUFFERS.out[:m])
                else:
                    _BUFFERS.out[:m].copy_(torch.index_select(yf, 0, idx))
            return y

    PoMEWrapper.__name__ = f"PoME{base_cls.__name__}"
    return PoMEWrapper


def register() -> None:
    """Entry point for `vllm.general_plugins`: opt-in via `POME_ENABLE=1`."""
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED:
        return
    if os.environ.get("POME_ENABLE") != "1" or os.environ.get("POME_DISABLE") == "1":
        return  # strictly opt-in: never patch unrelated vLLM processes
    _REGISTERED = True

    from vllm.model_executor.models.registry import ModelRegistry

    candidates = list(_DEFAULT_ARCHITECTURES)
    extra = os.environ.get("POME_WRAP_ARCHS", "").strip()
    if extra:
        for spec in extra.split(","):
            if ":" in spec:
                mod_name, cls_name = spec.split(":", 1)
                candidates.append((mod_name.strip(), cls_name.strip()))

    registered_names: set[str] = set()
    for module_name, cls_name in candidates:
        try:
            module = importlib.import_module(module_name)
            base_cls = getattr(module, cls_name)
        except (ImportError, AttributeError):
            continue
        ModelRegistry.register_model(f"PoME{cls_name}", _make_wrapper(base_cls))
        registered_names.add(cls_name)

    # Dynamic universal fallback: wrap any vLLM-supported architecture passed in POME_TARGET_ARCH
    target_arch = os.environ.get("POME_TARGET_ARCH", "").strip()
    if target_arch and target_arch not in registered_names:
        with suppress(Exception):
            dyn_cls = ModelRegistry._try_load_model_cls(target_arch)
            if isinstance(dyn_cls, type):
                ModelRegistry.register_model(f"PoME{target_arch}", _make_wrapper(dyn_cls))
                registered_names.add(target_arch)

    if registered_names:
        _patch_model_runner()


try:
    import torch
except ImportError:  # pragma: no cover - plugin only loads where vllm lives
    torch = None
