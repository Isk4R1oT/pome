"""Engine instrumentation: capture last-hidden-state activations for proofs.

Proofs must be computed inside the serving process — hidden states never
leave it in raw form. The capture layer is engine-agnostic (a forward hook on
the final decoder norm); per-engine adapters only wire the hook into the
engine's model lifecycle.

Performance contract: capture must not break CUDA graph replay and must not
synchronize the decode pipeline per token. The PoC path collects rows eagerly
(equivalent to toploc-experiments) and defers proof computation to chunk
boundaries; the graph-safe ring-buffer path is the first kernel-optimization
target and must be measured before it is written (docs/03).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pome.proofs.base import ProofEngine


class ProofCapture:
    """Forward-hook capture of last-norm rows, aligned to generated tokens.

    Alignment contract (batch=1 greedy decode, enforced eager): the hook
    fires once per model forward — prefill first, then one forward per
    generated token. Row i is the last-position activation that predicted
    generated token i, so `rows[:len(tokens)]` pairs with the token stream.
    """

    def __init__(self, proof_engine: ProofEngine) -> None:
        self._engine = proof_engine
        self._forward_rows: list[np.ndarray] = []
        self._hook_handle = None

    # ------------------------------------------------------------ torch hook
    def attach(self, model: Any) -> None:
        """Register a forward hook on the final decoder norm (HF layout)."""
        _require_torch()
        last_norm = model.model.norm

        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            self._forward_rows.append(hidden[:, -1, :].detach().float().cpu().numpy()[0])

        self._hook_handle = last_norm.register_forward_hook(hook)

    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    # ------------------------------------------------------------- ingestion
    def take_rows(self) -> list[np.ndarray]:
        rows = self._forward_rows
        self._forward_rows = []
        return rows

    def reset(self) -> None:
        self._forward_rows = []

    # ---------------------------------------------------------------- chunks
    def build_chunks(
        self,
        rows: list[np.ndarray],
        token_ids: list[int],
    ) -> list[tuple[tuple[int, ...], bytes]]:
        """Group (row, token) pairs into proof chunks of engine.chunk_size."""
        if len(rows) < len(token_ids):
            raise ValueError(f"only {len(rows)} rows for {len(token_ids)} tokens")
        chunks: list[tuple[tuple[int, ...], bytes]] = []
        cs = self._engine.chunk_size
        for start in range(0, len(token_ids), cs):
            part_tokens = token_ids[start : start + cs]
            part_rows = np.stack(rows[start : start + len(part_tokens)])
            tokens_arr = np.array(part_tokens, dtype=np.int64)
            proof = self._engine.commit_chunk(part_rows, tokens_arr)
            chunks.append((tuple(part_tokens), proof))
        return chunks


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        msg = "instrumentation requires torch: pip install pome[instrument]"
        raise RuntimeError(msg) from exc
    return torch
