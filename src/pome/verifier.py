"""Verifier SDK: turns an envelope plus local knowledge into a tier verdict.

Normative check order (docs/02-protocol-spec.md §5):
1. Manifest lookup + signature verification (if trusted keys configured) -> UNSUPPORTED/REJECTED
2. Envelope structure, hash chain, optional provider signature, request binding,
   client_nonce, freshness window, nonce replay -> else REJECTED
3. Proof profile enforcement + activation proof validation against reference model
   + emitted-token consistency (when reference supports lm_head checking)
   + token-weighted coverage ratio -> VERIFIED-SOFT / DEGRADED / REJECTED
4. Hardware attestation verification (bound to envelope chain_head) -> VERIFIED-FULL
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from numpy.typing import NDArray

from pome.attestation import AttestationBackend, parse_attestation
from pome.envelope import ResponseEnvelope
from pome.manifest import ModelManifest, PublisherKind
from pome.proofs.base import ProofEngine, ProofValidationError


class Tier(StrEnum):
    VERIFIED_FULL = "VERIFIED-FULL"
    VERIFIED_SOFT = "VERIFIED-SOFT"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"
    UNSUPPORTED = "UNSUPPORTED"


_TIER_RANK: dict[Tier, int] = {
    Tier.REJECTED: 0,
    Tier.UNSUPPORTED: 1,
    Tier.DEGRADED: 2,
    Tier.VERIFIED_SOFT: 3,
    Tier.VERIFIED_FULL: 4,
}


@dataclass(frozen=True)
class Verdict:
    tier: Tier
    reason: str
    coverage: str = ""
    meets_policy: bool = True


@dataclass(frozen=True)
class Policy:
    min_tier: Tier = Tier.VERIFIED_SOFT
    allow_publisher_self: bool = True
    freshness_window_seconds: int = 300
    required_proof_ratio: float = 1.0
    require_manifest_signature: bool = False
    require_envelope_signature: bool = False
    enforce_proof_profile: bool = True


class ManifestRegistry(Protocol):
    def get(self, manifest_ref: str) -> ModelManifest | None: ...


class DictManifestRegistry:
    def __init__(self, manifests: dict[str, ModelManifest]) -> None:
        self._manifests = manifests

    def get(self, manifest_ref: str) -> ModelManifest | None:
        return self._manifests.get(manifest_ref)


class InMemoryNonceCache:
    """Thread-safe, bounded TTL nonce cache for client-side replay protection."""

    def __init__(self, max_size: int = 100_000, ttl_seconds: int = 600) -> None:
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def check_and_remember(self, nonce: str, now: float | None = None) -> bool:
        if not nonce:
            return False
        ts = time.time() if now is None else now
        with self._lock:
            self._evict(ts)
            if nonce in self._seen:
                return False
            self._seen[nonce] = ts
            while len(self._seen) > self._max_size:
                self._seen.popitem(last=False)
            return True

    def _evict(self, now: float) -> None:
        if self._ttl_seconds <= 0:
            return
        cutoff = now - self._ttl_seconds
        while self._seen:
            oldest_key, oldest_ts = next(iter(self._seen.items()))
            if oldest_ts >= cutoff:
                break
            self._seen.pop(oldest_key)


class ReferenceModel(Protocol):
    """Loads the manifest-pinned model and recomputes activations."""

    def last_hidden_states_for_chunk(
        self,
        prompt_token_ids: list[int],
        chunk_token_ids: tuple[int, ...],
        preceding_generated: list[int],
    ) -> np.ndarray:
        """Return [len(chunk_token_ids), hidden_dim] last-hidden-state rows for
        the given chunk, conditioned on the prompt and preceding tokens."""
        ...


@runtime_checkable
class SinglePassReferenceModel(Protocol):
    """Optional fast O(L) single-pass prefill reference model with token checking."""

    def recompute_all(
        self,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
    ) -> NDArray[np.float32]:
        """Run one causal forward pass on prompt + generated[:-1] and return
        [len(generated_token_ids), hidden_dim] rows."""
        ...

    def verify_emitted_tokens(
        self,
        hidden_states: NDArray[np.float32],
        generated_token_ids: list[int],
    ) -> None:
        """Verify that every emitted token (including the final token) is
        consistent with lm_head(hidden_states). Raises ProofValidationError."""
        ...


class PrefillReferenceModel:
    """Single-pass O(L) HuggingFace/PyTorch causal LM reference verifier.

    Runs ONE forward pass on `prompt_token_ids + generated_token_ids[:-1]`
    (prefill speed — 10-100x faster than autoregressive decode) and verifies
    both last-layer hidden states and emitted-token consistency via `lm_head`
    (closing the final-token and 1-token arbitrary forgery vulnerability).
    """

    def __init__(
        self,
        model: Any,
        *,
        device: str | None = None,
        token_top_k: int = 1,
        max_logprob_gap: float | None = None,
    ) -> None:
        if token_top_k < 1:
            raise ValueError("token_top_k must be >= 1")
        self._model = model
        self._device = device
        self._token_top_k = token_top_k
        self._max_logprob_gap = max_logprob_gap

    def recompute_all(
        self,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
    ) -> NDArray[np.float32]:
        import torch

        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty for prefill verification")
        if not generated_token_ids:
            raise ValueError("generated_token_ids must be non-empty")

        seq = list(prompt_token_ids) + list(generated_token_ids[:-1])
        dev = self._device or str(next(self._model.parameters()).device)
        input_ids = torch.tensor([seq], dtype=torch.long, device=dev)
        with torch.no_grad():
            out = self._model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            last_h = out.hidden_states[-1][0]  # [P + G - 1, H]
            start = len(prompt_token_ids) - 1
            rows = last_h[start : start + len(generated_token_ids)].float().cpu().numpy()
        return np.asarray(rows, dtype=np.float32)

    def verify_emitted_tokens(
        self,
        hidden_states: NDArray[np.float32],
        generated_token_ids: list[int],
    ) -> None:
        import torch

        lm_head = getattr(self._model, "lm_head", None)
        if lm_head is None and hasattr(self._model, "get_output_embeddings"):
            lm_head = self._model.get_output_embeddings()
        if lm_head is None:
            raise ProofValidationError("reference model has no lm_head for token verification")

        dev = self._device or str(next(lm_head.parameters()).device)
        dtype = next(lm_head.parameters()).dtype
        h_tensor = torch.tensor(hidden_states, dtype=dtype, device=dev)
        with torch.no_grad():
            logits = lm_head(h_tensor).float()  # [G, V]
            if self._max_logprob_gap is not None:
                log_probs = torch.log_softmax(logits, dim=-1)
                max_lp = log_probs.max(dim=-1).values
                for i, tid in enumerate(generated_token_ids):
                    gap = float((max_lp[i] - log_probs[i, tid]).item())
                    if gap > self._max_logprob_gap:
                        raise ProofValidationError(
                            f"emitted token {tid} at pos {i} has logprob gap {gap:.2f} "
                            f"> {self._max_logprob_gap:.2f}"
                        )
            else:
                topk_ids = torch.topk(logits, k=self._token_top_k, dim=-1).indices.cpu().numpy()
                for i, tid in enumerate(generated_token_ids):
                    if int(tid) not in topk_ids[i]:
                        raise ProofValidationError(
                            f"emitted token {tid} at pos {i} not in reference "
                            f"top-{self._token_top_k}"
                        )

    def last_hidden_states_for_chunk(
        self,
        prompt_token_ids: list[int],
        chunk_token_ids: tuple[int, ...],
        preceding_generated: list[int],
    ) -> np.ndarray:
        all_gen = list(preceding_generated) + list(chunk_token_ids)
        rows = self.recompute_all(prompt_token_ids, all_gen)
        return rows[len(preceding_generated) :]


@dataclass
class Verifier:
    registry: ManifestRegistry
    policy: Policy = field(default_factory=Policy)
    nonce_cache: InMemoryNonceCache = field(default_factory=InMemoryNonceCache)
    trusted_publisher_keys: dict[str, Ed25519PublicKey] = field(default_factory=dict)
    attestation_backend: AttestationBackend | None = None

    def verify(
        self,
        envelope: ResponseEnvelope,
        expected_request_digest: str,
        reference: ReferenceModel | None = None,
        engine: ProofEngine | None = None,
        *,
        prompt_token_ids: list[int] | None = None,
        expected_client_nonce: str | None = None,
        provider_public_key: Ed25519PublicKey | None = None,
        now: float | None = None,
    ) -> Verdict:
        manifest = self.registry.get(envelope.manifest_ref)
        if manifest is None:
            return self._verdict(Tier.UNSUPPORTED, "unknown manifest")

        # 1. Manifest trust & signature checks
        if not self.policy.allow_publisher_self and manifest.publisher_kind is PublisherKind.SELF:
            return self._verdict(Tier.REJECTED, "self-published manifest not allowed by policy")

        pub_key = self.trusted_publisher_keys.get(manifest.publisher_key_id)
        if pub_key is not None:
            if not manifest.verify_signature(pub_key):
                return self._verdict(Tier.REJECTED, "invalid manifest signature")
        elif self.policy.require_manifest_signature:
            return self._verdict(
                Tier.UNSUPPORTED, f"untrusted manifest publisher key: {manifest.publisher_key_id}"
            )

        # 2. Envelope structural, signature, freshness & replay checks
        if not envelope.verify_chain():
            return self._verdict(Tier.REJECTED, "hash chain broken")

        if provider_public_key is not None:
            if not envelope.verify_signature(provider_public_key):
                return self._verdict(Tier.REJECTED, "invalid envelope signature")
        elif self.policy.require_envelope_signature:
            return self._verdict(Tier.REJECTED, "missing required envelope signature")

        if envelope.request_digest != expected_request_digest:
            return self._verdict(Tier.REJECTED, "request digest mismatch")

        if expected_client_nonce is not None and envelope.client_nonce != expected_client_nonce:
            return self._verdict(Tier.REJECTED, "client_nonce mismatch")

        ts_now = time.time() if now is None else now
        if self.policy.freshness_window_seconds > 0:
            fresh_err = _check_freshness(
                envelope.issued_at, ts_now, self.policy.freshness_window_seconds
            )
            if fresh_err is not None:
                return self._verdict(Tier.REJECTED, fresh_err)

        if not self.nonce_cache.check_and_remember(envelope.nonce, now=ts_now):
            return self._verdict(Tier.REJECTED, "nonce replay")

        if reference is None or engine is None:
            return self._verdict(Tier.DEGRADED, "no reference model: structural checks only")

        # 3. Proof profile enforcement
        if self.policy.enforce_proof_profile:
            profile_err = _check_proof_profile(manifest, engine)
            if profile_err is not None:
                return self._verdict(Tier.REJECTED, profile_err)

        for chunk in envelope.chunks:
            max_cs = manifest.proof_profile.chunk_size
            if len(chunk.token_ids) == 0 or len(chunk.token_ids) > max_cs:
                return self._verdict(
                    Tier.REJECTED,
                    f"chunk {chunk.index} token count {len(chunk.token_ids)} violates "
                    f"profile chunk_size={manifest.proof_profile.chunk_size}",
                )

        # 4. Activation recomputation & proof validation
        p_ids = list(prompt_token_ids) if prompt_token_ids is not None else []
        all_generated = envelope.all_token_ids
        total_tokens = len(all_generated)
        if total_tokens == 0:
            return self._verdict(Tier.REJECTED, "envelope has zero generated tokens")

        precomputed_rows: NDArray[np.float32] | None = None
        if isinstance(reference, SinglePassReferenceModel):
            try:
                precomputed_rows = reference.recompute_all(p_ids, all_generated)
                reference.verify_emitted_tokens(precomputed_rows, all_generated)
            except (ProofValidationError, ValueError) as exc:
                return self._verdict(Tier.REJECTED, f"reference token check failed: {exc}")

        generated: list[int] = []
        validated_tokens = 0
        validated_chunks = 0
        offset = 0
        for chunk in envelope.chunks:
            n_tok = len(chunk.token_ids)
            if not chunk.proof:
                generated.extend(chunk.token_ids)
                offset += n_tok
                continue
            if precomputed_rows is not None:
                ref_hidden: np.ndarray = precomputed_rows[offset : offset + n_tok]
            else:
                ref_hidden = reference.last_hidden_states_for_chunk(
                    prompt_token_ids=p_ids,
                    chunk_token_ids=chunk.token_ids,
                    preceding_generated=generated,
                )
            try:
                engine.validate_chunk(
                    chunk.proof,
                    ref_hidden,
                    np.array(chunk.token_ids, dtype=np.int64),
                )
            except (ProofValidationError, ValueError) as exc:
                return self._verdict(Tier.REJECTED, f"proof validation failed: {exc}")
            generated.extend(chunk.token_ids)
            validated_tokens += n_tok
            validated_chunks += 1
            offset += n_tok

        proof_ratio = validated_tokens / total_tokens
        coverage = (
            f"tokens {validated_tokens}/{total_tokens} "
            f"(chunks {validated_chunks}/{len(envelope.chunks)})"
        )
        if proof_ratio < self.policy.required_proof_ratio:
            return self._verdict(
                Tier.DEGRADED, f"proof coverage {proof_ratio:.2f} below policy", coverage
            )

        # 5. Optional Tier FULL hardware attestation upgrade
        if envelope.attestation is not None and self.attestation_backend is not None:
            try:
                block = parse_attestation(envelope.attestation)
                if self.attestation_backend.verify(block, expected_chain_head=envelope.chain_head):
                    return self._verdict(
                        Tier.VERIFIED_FULL, "proofs and hardware attestation valid", coverage
                    )
            except (KeyError, TypeError, ValueError):
                return self._verdict(Tier.REJECTED, "malformed attestation block", coverage)

        return self._verdict(Tier.VERIFIED_SOFT, "all proofs valid", coverage)

    def _verdict(self, tier: Tier, reason: str, coverage: str = "") -> Verdict:
        meets = _TIER_RANK[tier] >= _TIER_RANK[self.policy.min_tier]
        return Verdict(tier=tier, reason=reason, coverage=coverage, meets_policy=meets)


def _check_proof_profile(manifest: ModelManifest, engine: ProofEngine) -> str | None:
    prof = manifest.proof_profile
    eng_sys = getattr(engine, "system_name", None)
    if eng_sys is not None and eng_sys != prof.system:
        return f"proof system mismatch: engine={eng_sys!r} != manifest={prof.system!r}"
    if engine.chunk_size != prof.chunk_size:
        return f"chunk_size mismatch: engine={engine.chunk_size} != manifest={prof.chunk_size}"
    return None


def _check_freshness(issued_at: str, now_ts: float, window_seconds: int) -> str | None:
    try:
        parsed = datetime.fromisoformat(issued_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        envelope_ts = parsed.timestamp()
    except ValueError:
        return f"invalid issued_at timestamp: {issued_at!r}"
    skew = abs(now_ts - envelope_ts)
    if skew > window_seconds:
        return f"envelope stale or clock skew {skew:.0f}s > {window_seconds}s"
    return None


# ------------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a PoME envelope (structural checks)")
    parser.add_argument("envelope", type=Path)
    parser.add_argument("--request-digest", required=True)
    parser.add_argument("--manifest", type=Path, help="Optional signed manifest JWS file")
    parser.add_argument("--client-nonce", default=None)
    args = parser.parse_args()

    envelope = ResponseEnvelope.from_json(args.envelope.read_text())
    if args.manifest is not None:
        manifest = ModelManifest.from_jws(args.manifest.read_text().strip())
        verifier = Verifier(
            registry=DictManifestRegistry({manifest.digest(): manifest}),
            policy=Policy(freshness_window_seconds=0),
        )
        verdict = verifier.verify(
            envelope,
            args.request_digest,
            expected_client_nonce=args.client_nonce,
        )
        print(json.dumps({"tier": verdict.tier, "reason": verdict.reason}))
        sys.exit(0 if verdict.tier is not Tier.REJECTED else 1)

    if not envelope.verify_chain():
        print(json.dumps({"tier": Tier.REJECTED, "reason": "hash chain broken"}))
        sys.exit(1)
    if envelope.request_digest != args.request_digest:
        print(json.dumps({"tier": Tier.REJECTED, "reason": "request digest mismatch"}))
        sys.exit(1)
    if args.client_nonce is not None and envelope.client_nonce != args.client_nonce:
        print(json.dumps({"tier": Tier.REJECTED, "reason": "client_nonce mismatch"}))
        sys.exit(1)
    print(
        json.dumps(
            {"tier": Tier.DEGRADED, "reason": "structural checks passed; no reference model"}
        )
    )


if __name__ == "__main__":
    main()
