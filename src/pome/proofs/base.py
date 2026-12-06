"""Proof engine contract."""

from __future__ import annotations

import hashlib
import struct
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32] | NDArray[np.float64]
IntArray = NDArray[np.int64]

TOKEN_COMMITMENT_BYTES = 16  # 128-bit SHA-256 truncation (64-bit collision resistance)
_MAX_UINT32 = (1 << 32) - 1


def token_commitment(token_ids: IntArray, domain: bytes) -> bytes:
    """128-bit domain-separated commitment over uint32 token IDs."""
    tids = np.asarray(token_ids).tolist()
    buf = bytearray(domain)
    for t in tids:
        val = int(t)
        if val < 0 or val > _MAX_UINT32:
            raise ValueError(f"token_id out of uint32 range: {val}")
        buf.extend(struct.pack(">I", val))
    return hashlib.sha256(bytes(buf)).digest()[:TOKEN_COMMITMENT_BYTES]


class ProofValidationError(Exception):
    """Raised when a proof fails validation (model substitution suspected)."""


@runtime_checkable
class ProofEngine(Protocol):
    """Binds last-hidden-state activations to generated token ids.

    `hidden_states` has shape [n_tokens, hidden_dim] for one chunk of
    generated tokens (1 <= n_tokens <= chunk_size). `token_ids` has shape [n_tokens].
    """

    system_name: str
    system_version: str
    chunk_size: int

    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        """Produce a compact proof from live activations (server side)."""
        ...

    def validate_chunk(
        self,
        proof: bytes,
        hidden_states: FloatArray,
        token_ids: IntArray,
    ) -> None:
        """Recompute activations (verifier side) and raise on mismatch."""
        ...
