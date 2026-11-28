"""Adapter for the published TOPLOC scheme (PrimeIntellect-ai/toploc).

Production-proven statistical verification: polynomial congruences over
top-k last-hidden-state activations, validated by exponent-intersection and
mantissa-error statistics rather than exact fingerprints. This is the same
class of scheme used by Prime Intellect in deployed networks (SYNTHETIC-2:
1,250+ GPUs, FPR 0.000925% over 4M samples) and by FLOP Network; thresholds
are governance data (manifest proof_profile), not code — bf16 defaults below
follow the toploc-experiments values (TEXP=38, TMEAN=10, TMEDIAN=8).

Wire format: ProofPoly.to_bytes() / from_bytes (uint16 modulus + coeffs).
Null proofs (silent generation failures upstream) are rejected — fail closed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pome.proofs.base import FloatArray, IntArray, ProofValidationError


class ToplocEngine:
    """TOPLOC build/verify with manifest-configured thresholds."""

    def __init__(
        self,
        chunk_size: int = 32,
        topk: int = 128,
        exp_threshold: int = 38,
        mean_threshold: float = 10.0,
        median_threshold: float = 8.0,
    ) -> None:
        try:
            from toploc.poly import build_proofs, verify_proofs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ToplocEngine requires the toploc package built from source: "
                "pip install git+https://github.com/PrimeIntellect-ai/toploc.git"
            ) from exc
        self._build = build_proofs
        self._verify = verify_proofs
        self.chunk_size = chunk_size
        self.topk = topk
        self.exp_threshold = exp_threshold
        self.mean_threshold = mean_threshold
        self.median_threshold = median_threshold

    # ------------------------------------------------------------------ server
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        acts = self._as_bf16_list(hidden_states)
        proofs = self._build(
            acts, decode_batching_size=self.chunk_size, topk=self.topk, skip_prefill=True
        )
        if not proofs:
            raise ProofValidationError("toploc produced no proofs for chunk")
        poly = proofs[0]
        if self._is_null(poly):
            raise ProofValidationError("toploc returned a null proof (generation failure)")
        return poly.to_bytes()

    # ---------------------------------------------------------------- verifier
    def validate_chunk(
        self,
        proof: bytes,
        hidden_states: FloatArray,
        token_ids: IntArray,
    ) -> None:
        from toploc.poly import ProofPoly  # type: ignore[import-not-found]

        poly = ProofPoly.from_bytes(proof)
        if self._is_null(poly):
            raise ProofValidationError("null proof in envelope (fail closed)")
        acts = self._as_bf16_list(hidden_states)
        results = self._verify(
            acts,
            [poly],
            decode_batching_size=self.chunk_size,
            topk=self.topk,
            skip_prefill=True,
        )
        if not results:
            raise ProofValidationError("toploc returned no verification results")
        res = results[0]
        exp = int(getattr(res, "exp_mismatches", 0))
        mean = float(getattr(res, "mant_err_mean", 0.0))
        median = float(getattr(res, "mant_err_median", 0.0))
        if exp > self.exp_threshold or mean > self.mean_threshold or median > self.median_threshold:
            raise ProofValidationError(
                f"toploc threshold breach: exp={exp}/{self.exp_threshold} "
                f"mean={mean:.2f}/{self.mean_threshold} median={median:.2f}/{self.median_threshold}"
            )

    # ---------------------------------------------------------------- internal
    def _as_bf16_list(self, hidden_states: FloatArray) -> list[Any]:
        import torch

        arr = np.asarray(hidden_states, dtype=np.float32)
        tensor = torch.tensor(arr, dtype=torch.bfloat16)
        return [tensor]

    def _is_null(self, poly: Any) -> bool:
        coeffs = getattr(poly, "coeffs", None)
        if coeffs is None:
            return False
        try:
            return not np.any(np.asarray(coeffs))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def available() -> bool:
        try:
            import toploc.poly  # noqa: F401
        except ImportError:
            return False
        return True
