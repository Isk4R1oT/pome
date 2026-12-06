"""Reference proof engine: set-based quantized top-k magnitude (index, value) pairs.

Design goals:
1. Honest float drift between implementations (vLLM vs HF bf16 kernels) stays
   inside tolerance without rank-boundary cascading: top-k entries are matched
   by neuron index (set intersection) rather than sorted slot position, so a
   single rank-k / rank-(k+1) tie flip counts as 1 mismatch instead of k.
2. Top-k selects neurons by absolute magnitude |h_i|, matching the per-row
   max(|h|) normalization and capturing both positive and negative outliers.
3. Any weight or prompt substitution moves activations outside tolerance.

Proof layout per chunk: 16-byte domain-separated SHA-256 token commitment,
then per position `k = min(top_k, hidden_dim)` entries of
`(uint16 index, int8 quantized value)` (3 bytes/entry).
"""

from __future__ import annotations

import struct

import numpy as np
from numpy.typing import NDArray

from pome.proofs.base import (
    TOKEN_COMMITMENT_BYTES,
    FloatArray,
    IntArray,
    ProofValidationError,
    token_commitment,
)

_Q_MAX = 100
_UINT16 = struct.Struct(">H")
_INT8 = struct.Struct("b")
_ENTRY_SIZE = 3  # uint16 index + int8 value
_TOKEN_DOMAIN = b"pome-naive-v0.2:"


class NaiveCongruenceEngine:
    """Set-based top-k magnitude (index, value) proofs with an element mismatch budget."""

    system_name: str = "pome-naive"
    system_version: str = "0.2"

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
        if not 0.0 <= max_mismatch_ratio <= 1.0:
            raise ValueError("max_mismatch_ratio must be in [0, 1]")
        if value_slack < 0:
            raise ValueError("value_slack must be non-negative")
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.rel_step = rel_step
        self.max_mismatch_ratio = max_mismatch_ratio
        self.value_slack = value_slack

    # ------------------------------------------------------------------ server
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        self._check_shapes(hidden_states, token_ids)
        indices, values = self._topk(np.asarray(hidden_states, dtype=np.float64))
        out = bytearray(token_commitment(token_ids, _TOKEN_DOMAIN))
        for row_idx, row_vals in zip(indices, values, strict=True):
            for idx, q in zip(row_idx, row_vals, strict=True):
                out.extend(_UINT16.pack(int(idx)))
                out.extend(_INT8.pack(int(q)))
        return bytes(out)

    # ---------------------------------------------------------------- verifier
    def validate_chunk(
        self,
        proof: bytes,
        hidden_states: FloatArray,
        token_ids: IntArray,
    ) -> None:
        self._check_shapes(hidden_states, token_ids)
        hs = np.asarray(hidden_states, dtype=np.float64)
        n_positions, hidden_dim = hs.shape
        k = min(self.top_k, hidden_dim)
        body_len = n_positions * k * _ENTRY_SIZE
        expected_len = TOKEN_COMMITMENT_BYTES + body_len
        if len(proof) != expected_len:
            raise ProofValidationError(
                f"proof length {len(proof)} != {expected_len} "
                f"(token commitment + {n_positions} positions x {k} pairs)"
            )
        if proof[:TOKEN_COMMITMENT_BYTES] != token_commitment(token_ids, _TOKEN_DOMAIN):
            raise ProofValidationError("token commitment mismatch (transcript tampering)")

        ref_indices, ref_values = self._topk(hs)
        mismatches = 0
        offset = TOKEN_COMMITMENT_BYTES
        for row in range(n_positions):
            ref_map = {
                int(ref_indices[row, j]): int(ref_values[row, j]) for j in range(k)
            }
            seen_claimed: set[int] = set()
            for _ in range(k):
                claimed_idx = _UINT16.unpack(proof[offset : offset + 2])[0]
                claimed_q = _INT8.unpack(proof[offset + 2 : offset + 3])[0]
                offset += _ENTRY_SIZE
                if claimed_idx in seen_claimed:
                    mismatches += 1
                    continue
                seen_claimed.add(claimed_idx)
                ref_q = ref_map.get(claimed_idx)
                if ref_q is None or abs(claimed_q - ref_q) > self.value_slack:
                    mismatches += 1

        total = n_positions * k
        budget = int(self.max_mismatch_ratio * total)
        if mismatches > budget:
            raise ProofValidationError(
                f"activation mismatch on {mismatches}/{total} entries (budget {budget})"
            )

    # ---------------------------------------------------------------- internal
    def _check_shapes(self, hidden_states: FloatArray, token_ids: IntArray) -> None:
        hs = np.asarray(hidden_states)
        if hs.ndim != 2:
            raise ValueError("hidden_states must be [n_tokens, hidden_dim]")
        if hs.shape[0] < 1 or hs.shape[0] > self.chunk_size:
            raise ValueError(
                f"chunk length {hs.shape[0]} out of range [1, {self.chunk_size}]"
            )
        if hs.shape[1] < 1 or hs.shape[1] > 65535:
            raise ValueError(f"hidden_dim {hs.shape[1]} must be in [1, 65535]")
        if hs.shape[0] != np.asarray(token_ids).shape[0]:
            raise ValueError("token count mismatch between hidden states and token ids")

    def _topk(self, hs: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int16]]:
        k = min(self.top_k, hs.shape[1])
        abs_hs = np.abs(hs)
        top_idx = np.argpartition(-abs_hs, kth=k - 1, axis=1)[:, :k]
        indices = np.sort(top_idx, axis=1)
        values = np.zeros((hs.shape[0], k), dtype=np.int16)
        for row in range(hs.shape[0]):
            row_vals = hs[row, indices[row]]
            scale = float(np.max(abs_hs[row])) * self.rel_step
            if scale == 0.0:
                continue
            q = np.rint(row_vals / scale)
            values[row] = np.clip(q, -_Q_MAX, _Q_MAX).astype(np.int16)
        return indices, values
