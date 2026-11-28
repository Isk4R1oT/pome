"""Reference proof engine: quantized top-k (index, value) pairs.

Design goals: (1) honest float drift between implementations (vLLM vs HF
bf16 kernels) must stay inside tolerance; (2) any weight/prompt substitution
must move activations outside tolerance — which requires binding BOTH the
top-k indices (which neurons fired; model-specific) and their values.
Indices alone discriminate models strongly; values alone do not, because
top-k values are all near the row max and per-row scaling collapses them.
This was an empirically discovered flaw of the first value-only version:
a ghost model passed when only normalized values were compared.

Proof layout per chunk: 4-byte token commitment, then per position `top_k`
entries of (uint16 index, int8 quantized value). Values are quantized
relative to the row max with step `rel_step`; an element mismatches when the
index differs or the quantized value differs by more than 1 bin. Validation
enforces an element mismatch budget (`max_mismatch_ratio`).

Calibration on live data (RTX 3090, Qwen3-1.7B bf16, vLLM 0.34 capture vs
HF reference): value-only 5% bins gave 15.6% flips; with indices and
step=8%/budget=15% the honest path passes while foreign activations mismatch
near 100%.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
from numpy.typing import NDArray

from pome.proofs.base import FloatArray, IntArray, ProofValidationError

_Q_MAX = 100
_UINT16 = struct.Struct(">H")
_ENTRY_SIZE = 3  # uint16 index + int8 value


class NaiveCongruenceEngine:
    """Top-k (index, value) proofs with an element mismatch budget."""

    def __init__(
        self,
        chunk_size: int = 32,
        top_k: int = 8,
        rel_step: float = 0.08,
        max_mismatch_ratio: float = 0.15,
        value_slack: int = 1,
    ) -> None:
        if chunk_size < 1 or top_k < 1:
            raise ValueError("chunk_size and top_k must be positive")
        if not 0.0 < rel_step < 1.0:
            raise ValueError("rel_step must be in (0, 1)")
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.rel_step = rel_step
        self.max_mismatch_ratio = max_mismatch_ratio
        self.value_slack = value_slack

    # ------------------------------------------------------------------ server
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        self._check_shapes(hidden_states, token_ids)
        indices, values = self._topk(np.asarray(hidden_states, dtype=np.float64))
        out = bytearray(self._token_commitment(token_ids))
        for row_idx, row_vals in zip(indices, values, strict=True):
            for idx, q in zip(row_idx, row_vals, strict=True):
                out.extend(_UINT16.pack(int(idx)))
                out.append(int(q) & 0xFF)
        return bytes(out)

    # ---------------------------------------------------------------- verifier
    def validate_chunk(
        self,
        proof: bytes,
        hidden_states: FloatArray,
        token_ids: IntArray,
    ) -> None:
        self._check_shapes(hidden_states, token_ids)
        n_positions = hidden_states.shape[0]
        body_len = n_positions * self.top_k * _ENTRY_SIZE
        if len(proof) != 4 + body_len:
            raise ProofValidationError(
                f"proof length {len(proof)} != {4 + body_len} "
                f"(token commitment + {n_positions} positions x {self.top_k} pairs)"
            )
        if proof[:4] != self._token_commitment(token_ids):
            raise ProofValidationError("token commitment mismatch (transcript tampering)")
        ref_indices, ref_values = self._topk(np.asarray(hidden_states, dtype=np.float64))
        mismatches = 0
        offset = 4
        for row in range(n_positions):
            for j in range(min(self.top_k, ref_indices.shape[1])):
                claimed_idx = _UINT16.unpack(proof[offset : offset + 2])[0]
                claimed_q = struct.unpack("b", proof[offset + 2 : offset + 3])[0]
                offset += _ENTRY_SIZE
                if (
                    claimed_idx != int(ref_indices[row, j])
                    or abs(claimed_q - int(ref_values[row, j])) > self.value_slack
                ):
                    mismatches += 1
        budget = int(self.max_mismatch_ratio * n_positions * self.top_k)
        if mismatches > budget:
            raise ProofValidationError(
                f"activation mismatch on {mismatches}/{n_positions * self.top_k} entries "
                f"(budget {budget})"
            )

    # ---------------------------------------------------------------- internal
    def _check_shapes(self, hidden_states: FloatArray, token_ids: IntArray) -> None:
        hs = np.asarray(hidden_states)
        if hs.ndim != 2:
            raise ValueError("hidden_states must be [n_tokens, hidden_dim]")
        if hs.shape[0] != np.asarray(token_ids).shape[0]:
            raise ValueError("token count mismatch between hidden states and token ids")

    def _topk(self, hs: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int16]]:
        k = min(self.top_k, hs.shape[1])
        top_idx = np.argpartition(-hs, kth=k - 1, axis=1)[:, :k]
        indices = np.sort(top_idx, axis=1)
        values = np.zeros((hs.shape[0], self.top_k), dtype=np.int16)
        for row in range(hs.shape[0]):
            row_vals = hs[row, indices[row]]
            scale = float(np.max(np.abs(hs[row]))) * self.rel_step
            if scale == 0.0:
                continue
            q = np.rint(row_vals / scale)
            values[row, :k] = np.clip(q, -_Q_MAX, _Q_MAX).astype(np.int16)
        return indices, values

    def _token_commitment(self, token_ids: IntArray) -> bytes:
        blob = b"".join(struct.pack("<I", int(t)) for t in np.asarray(token_ids).tolist())
        return hashlib.sha256(blob).digest()[:4]
