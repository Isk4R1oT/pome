"""Proof engine contract."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32] | NDArray[np.float64]
IntArray = NDArray[np.int64]


class ProofValidationError(Exception):
    """Raised when a proof fails validation (model substitution suspected)."""


@runtime_checkable
class ProofEngine(Protocol):
    """Binds last-hidden-state activations to generated token ids.

    `hidden_states` has shape [n_tokens, hidden_dim] for one chunk of
    generated tokens (chunk_size tokens). `token_ids` has shape [n_tokens].
    """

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
