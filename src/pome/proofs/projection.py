"""EXPERIMENTAL: Manifest-seeded random projection proof baseline.

NOTE: This engine is an experimental research baseline and is NOT recommended
for production security without empirical calibration (ROC/FNR against adaptive
surrogates and quantization). For production Tier SOFT verification, use
`ToplocEngine` (or `NaiveCongruenceEngine` for zero-dependency CPU testing).

Proof layout per chunk: 16-byte domain-separated SHA-256 token commitment,
then per token `n_projections` int8 quantized projections.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

from pome.proofs.base import (
    TOKEN_COMMITMENT_BYTES,
    FloatArray,
    IntArray,
    ProofValidationError,
    token_commitment,
)

_TOKEN_DOMAIN = b"pome-projection-v0.2:"


class ProjectionEngine:
    """Experimental random-projection fingerprints seeded by a manifest digest."""

    system_name: str = "pome-projection"
    system_version: str = "0.2"

    def __init__(
        self,
        *,
        manifest_seed: str,
        chunk_size: int = 32,
        n_projections: int = 16,
        hidden_dim: int = 2048,
        rel_step: float = 0.04,
        max_mismatch_ratio: float = 0.25,
        value_slack: int = 1,
    ) -> None:
        if not manifest_seed:
            raise ValueError("manifest_seed must be a non-empty manifest digest or nonce")
        if chunk_size < 1 or n_projections < 1 or hidden_dim < 1:
            raise ValueError("chunk_size, n_projections, hidden_dim must be positive")
        if not 0.0 < rel_step < 1.0:
            raise ValueError("rel_step must be in (0, 1)")
        if not 0.0 <= max_mismatch_ratio <= 1.0:
            raise ValueError("max_mismatch_ratio must be in [0, 1]")
        if value_slack < 0:
            raise ValueError("value_slack must be non-negative")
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
        out = bytearray(token_commitment(token_ids, _TOKEN_DOMAIN))
        for row in scores:
            scale = float(np.max(np.abs(row)))
            step = scale * self.rel_step if scale > 0.0 else 1.0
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
        expected_len = TOKEN_COMMITMENT_BYTES + body_len
        if len(proof) != expected_len:
            raise ProofValidationError(
                f"proof length {len(proof)} != {expected_len} "
                f"(token commitment + {n_positions} x {self.n_projections} projections)"
            )
        if proof[:TOKEN_COMMITMENT_BYTES] != token_commitment(token_ids, _TOKEN_DOMAIN):
            raise ProofValidationError("token commitment mismatch (transcript tampering)")
        claimed = np.frombuffer(proof[TOKEN_COMMITMENT_BYTES:], dtype=np.int8).reshape(
            n_positions, self.n_projections
        )
        ref = self._project(hidden_states)
        mismatches = 0
        for i in range(n_positions):
            scale = float(np.max(np.abs(ref[i])))
            step = scale * self.rel_step if scale > 0.0 else 1.0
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
        digest = hashlib.sha256(seed.encode("utf-8")).digest()
        words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]
        rng = np.random.default_rng(np.random.SeedSequence(words))
        mat: NDArray[np.float64] = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64),
            size=(self.n_projections, self.hidden_dim),
        )
        result: NDArray[np.float64] = mat / np.sqrt(float(self.hidden_dim))
        return result

    def _project(self, hidden_states: FloatArray) -> NDArray[np.float64]:
        hs = np.asarray(hidden_states, dtype=np.float64)
        proj: NDArray[np.float64] = np.matmul(hs, self._projections.T)
        return proj

    def _check_shapes(self, hidden_states: FloatArray, token_ids: IntArray) -> None:
        hs = np.asarray(hidden_states)
        if hs.ndim != 2:
            raise ValueError("hidden_states must be [n_tokens, hidden_dim]")
        if hs.shape[0] < 1 or hs.shape[0] > self.chunk_size:
            raise ValueError(
                f"chunk length {hs.shape[0]} out of range [1, {self.chunk_size}]"
            )
        if hs.shape[1] != self.hidden_dim:
            raise ValueError(f"hidden_dim {hs.shape[1]} != engine {self.hidden_dim}")
        if hs.shape[0] != np.asarray(token_ids).shape[0]:
            raise ValueError("token count mismatch between hidden states and token ids")
