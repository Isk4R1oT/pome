"""Adapter for the published TOPLOC scheme (PrimeIntellect-ai/toploc).

Production-proven statistical verification: polynomial congruences over
top-k last-hidden-state activations, validated by exponent-intersection and
mantissa-error statistics rather than exact fingerprints. Thresholds come from
manifest `proof_profile` data rather than hardcoded constants.

Wire format (v0.2): 16-byte domain-separated SHA-256 token commitment followed
by `ProofPoly.to_bytes()`. Both null proofs and missing upstream result fields
fail CLOSED.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pome.proofs.base import (
    TOKEN_COMMITMENT_BYTES,
    FloatArray,
    IntArray,
    ProofValidationError,
    token_commitment,
)

if TYPE_CHECKING:
    from pome.manifest import ProofProfile

_TOKEN_DOMAIN = b"pome-toploc-v0.2:"


class ToplocEngine:
    """TOPLOC build/verify with manifest-configured thresholds and token binding."""

    system_name: str = "toploc"
    system_version: str = "0.2"

    def __init__(
        self,
        chunk_size: int = 32,
        topk: int = 128,
        exp_threshold: int = 38,
        mean_threshold: float = 10.0,
        median_threshold: float = 8.0,
        *,
        _build_fn: Any = None,
        _verify_fn: Any = None,
        _proof_cls: Any = None,
    ) -> None:
        if chunk_size < 1 or topk < 1:
            raise ValueError("chunk_size and topk must be positive")
        if _build_fn is not None and _verify_fn is not None and _proof_cls is not None:
            self._build = _build_fn
            self._verify = _verify_fn
            self._proof_cls = _proof_cls
        else:
            try:
                from toploc.poly import ProofPoly, build_proofs, verify_proofs
            except ImportError as exc:
                raise RuntimeError(
                    "ToplocEngine requires the toploc package built from source: "
                    "pip install git+https://github.com/PrimeIntellect-ai/toploc.git"
                ) from exc
            self._build = build_proofs
            self._verify = verify_proofs
            self._proof_cls = ProofPoly
        self.chunk_size = chunk_size
        self.topk = topk
        self.exp_threshold = exp_threshold
        self.mean_threshold = mean_threshold
        self.median_threshold = median_threshold

    @classmethod
    def from_profile(cls, profile: ProofProfile) -> ToplocEngine:
        if profile.system != cls.system_name:
            raise ValueError(f"profile system {profile.system!r} != {cls.system_name!r}")
        return cls(
            chunk_size=profile.chunk_size,
            topk=profile.top_k,
            exp_threshold=profile.exp_threshold if profile.exp_threshold is not None else 38,
            mean_threshold=profile.mean_threshold if profile.mean_threshold is not None else 10.0,
            median_threshold=(
                profile.median_threshold if profile.median_threshold is not None else 8.0
            ),
        )

    # ------------------------------------------------------------------ server
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes:
        self._check_shapes(hidden_states, token_ids)
        tok_commit = token_commitment(token_ids, _TOKEN_DOMAIN)
        acts = self._as_bf16_list(hidden_states)
        proofs = self._build(
            acts, decode_batching_size=self.chunk_size, topk=self.topk, skip_prefill=False
        )
        if not proofs or len(proofs) != 1:
            raise ProofValidationError(
                f"toploc produced {len(proofs) if proofs else 0} proofs for 1 chunk"
            )
        poly = proofs[0]
        if self._is_null(poly):
            raise ProofValidationError("toploc returned a null proof (generation failure)")
        poly_bytes = bytes(poly.to_bytes())
        return tok_commit + poly_bytes

    # ---------------------------------------------------------------- verifier
    def validate_chunk(
        self,
        proof: bytes,
        hidden_states: FloatArray,
        token_ids: IntArray,
    ) -> None:
        self._check_shapes(hidden_states, token_ids)
        if len(proof) <= TOKEN_COMMITMENT_BYTES:
            raise ProofValidationError("toploc proof too short")
        expected_commit = token_commitment(token_ids, _TOKEN_DOMAIN)
        if proof[:TOKEN_COMMITMENT_BYTES] != expected_commit:
            raise ProofValidationError("token commitment mismatch (transcript tampering)")

        try:
            poly = self._proof_cls.from_bytes(proof[TOKEN_COMMITMENT_BYTES:])
        except Exception as exc:  # noqa: BLE001
            raise ProofValidationError(f"malformed toploc proof: {exc}") from exc

        if self._is_null(poly):
            raise ProofValidationError("null proof in envelope (fail closed)")

        acts = self._as_bf16_list(hidden_states)
        results = self._verify(
            acts,
            [poly],
            decode_batching_size=self.chunk_size,
            topk=self.topk,
            skip_prefill=False,
        )
        if not results or len(results) != 1:
            raise ProofValidationError("toploc returned invalid verification result count")
        res = results[0]
        exp = self._require_metric(res, "exp_mismatches")
        mean = self._require_metric(res, "mant_err_mean")
        median = self._require_metric(res, "mant_err_median")
        if exp > self.exp_threshold or mean > self.mean_threshold or median > self.median_threshold:
            raise ProofValidationError(
                f"toploc threshold breach: exp={int(exp)}/{self.exp_threshold} "
                f"mean={mean:.2f}/{self.mean_threshold} median={median:.2f}/{self.median_threshold}"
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
        if hs.shape[0] != np.asarray(token_ids).shape[0]:
            raise ValueError("token count mismatch between hidden states and token ids")

    @staticmethod
    def _require_metric(res: Any, name: str) -> float:
        if not hasattr(res, name):
            raise ProofValidationError(
                f"toploc verifier result missing required field {name!r} (fail closed)"
            )
        val = getattr(res, name)
        if val is None:
            raise ProofValidationError(f"toploc verifier result field {name!r} is None")
        return float(val)

    def _as_bf16_list(self, hidden_states: FloatArray) -> list[Any]:
        import torch

        arr = np.asarray(hidden_states, dtype=np.float32)
        tensor = torch.tensor(arr, dtype=torch.bfloat16)
        return [tensor]

    def _is_null(self, poly: Any) -> bool:
        coeffs = getattr(poly, "coeffs", None)
        if coeffs is None:
            return True  # fail closed if proof object has no coefficients
        try:
            return not bool(np.any(np.asarray(coeffs)))
        except Exception:  # noqa: BLE001
            return True  # fail closed on malformed proof objects

    @staticmethod
    def available() -> bool:
        try:
            import toploc.poly  # noqa: F401
        except ImportError:
            return False
        return True
