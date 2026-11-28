"""Batch-agnostic proof engine: manifest-seeded random projection fingerprints.

Design rationale (docs/10-batch-agnostic.md): concurrent continuous batching
changes low-level kernel reductions (split-KV, GEMM tiling), which flips
bit-level results and near-tie top-k sets — measured across the literature
and in our drift runs. Exact top-k fingerprints are therefore brittle under
batching without any engine changes. Random projections average per-coordinate
noise: for a row h and noise delta with ||delta|| << ||h||, a fixed projection
r gives |r·delta| ~ ||delta||/sqrt(H) * O(1) while |r·h| ~ ||h||/sqrt(H) *
O(1); the relative perturbation of the projection mirrors ||delta||/||h||.
Coarse quantization (step >> measured cross-batch drift) makes the fingerprint
batch-agnostic BY CONSTRUCTION, while a substituted model changes h by O(||h||)
and flips the projections wholesale.

The projection matrix is derived from the manifest digest, so the publisher
(e.g. upstream model signer) fixes the measurement basis; the server cannot
choose a favorable basis.

Proof layout per chunk: 4-byte token commitment, then per token N int8
quantized projections.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
from numpy.typing import NDArray

from pome.proofs.base import FloatArray, IntArray, ProofValidationError

_INT8 = struct.Struct("b")


class ProjectionEngine:
    """Random-projection fingerprints with a drift-margin quantization step."""

    def __init__(
        self,
        chunk_size: int = 32,
        n_projections: int = 8,
        hidden_dim: int = 2048,
        manifest_seed: str = "pome-projection-v1",
        rel_step: float = 0.04,
        max_mismatch_ratio: float = 0.25,
        value_slack: int = 1,
    ) -> None:
        if chunk_size < 1 or n_projections < 1 or hidden_dim < 1:
            raise ValueError("chunk_size, n_projections, hidden_dim must be positive")
        self.chunk_size = chunk_size
        self.n_projections = n_projections
        self.hidden_dim = hidden_dim
        self.rel_step = rel_step
        self.max_mismatch_ratio = max_mismatch_ratio
        self.value_slack = value_slack
        self._projections = self._derive_matrix(manifest_seed)

    # ------------------------------------------------------------------ server
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        self._check_shapes(hidden_states, token_ids)
        scores = self._project(hidden_states)
        out = bytearray(self._token_commitment(token_ids))
        for row in scores:
            scale = float(np.max(np.abs(row)))
            step = scale * self.rel_step if scale > 0 else 1.0
            q = np.clip(np.rint(row / step), -127, 127).astype(np.int8)
            out.extend(q.tobytes())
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
        body_len = n_positions * self.n_projections
        if len(proof) != 4 + body_len:
            raise ProofValidationError(
                f"proof length {len(proof)} != {4 + body_len} "
                f"(token commitment + {n_positions} x {self.n_projections} projections)"
            )
        if proof[:4] != self._token_commitment(token_ids):
            raise ProofValidationError("token commitment mismatch (transcript tampering)")
        claimed = np.frombuffer(proof[4:], dtype=np.int8).reshape(n_positions, self.n_projections)
        ref = self._project(hidden_states)
        mismatches = 0
        for i in range(n_positions):
            scale = float(np.max(np.abs(ref[i])))
            step = scale * self.rel_step if scale > 0 else 1.0
            q = np.clip(np.rint(ref[i] / step), -127, 127).astype(np.int8)
            bad = np.count_nonzero(
                np.abs(claimed[i].astype(int) - q.astype(int)) > self.value_slack
            )
            mismatches += int(bad)
        total = n_positions * self.n_projections
        budget = int(self.max_mismatch_ratio * total)
        if mismatches > budget:
            raise ProofValidationError(
                f"projection mismatch on {mismatches}/{total} entries (budget {budget})"
            )

    # ---------------------------------------------------------------- internal
    def _derive_matrix(self, seed: str) -> NDArray[np.float64]:
        digest = hashlib.sha256(seed.encode()).digest()
        state = int.from_bytes(digest[:8], "big")
        rng = np.random.default_rng(state)
        mat = rng.choice([-1.0, 1.0], size=(self.n_projections, self.hidden_dim))
        return mat / np.sqrt(self.hidden_dim)

    def _project(self, hidden_states: FloatArray) -> NDArray[np.float64]:
        hs = np.asarray(hidden_states, dtype=np.float64)
        return hs @ self._projections.T

    def _check_shapes(self, hidden_states: FloatArray, token_ids: IntArray) -> None:
        hs = np.asarray(hidden_states)
        if hs.ndim != 2:
            raise ValueError("hidden_states must be [n_tokens, hidden_dim]")
        if hs.shape[1] != self.hidden_dim:
            raise ValueError(f"hidden_dim {hs.shape[1]} != engine {self.hidden_dim}")
        if hs.shape[0] != np.asarray(token_ids).shape[0]:
            raise ValueError("token count mismatch between hidden states and token ids")

    def _token_commitment(self, token_ids: IntArray) -> bytes:
        blob = b"".join(struct.pack("<I", int(t)) for t in np.asarray(token_ids).tolist())
        return hashlib.sha256(blob).digest()[:4]
