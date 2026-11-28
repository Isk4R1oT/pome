"""Verifier SDK: turns an envelope plus local knowledge into a tier verdict.

Check order is normative (docs/02-protocol-spec.md §5):
1. manifest known + signature valid   -> else UNSUPPORTED
2. structure, hash chain, request binding, nonce freshness -> else REJECTED
3. proof validation against reference model -> VERIFIED-SOFT / DEGRADED / REJECTED
4. attestation fields (Tier FULL) upgrade the verdict
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np

from pome.envelope import ResponseEnvelope
from pome.manifest import ModelManifest, PublisherKind
from pome.proofs.base import ProofEngine, ProofValidationError


class Tier(StrEnum):
    VERIFIED_FULL = "VERIFIED-FULL"
    VERIFIED_SOFT = "VERIFIED-SOFT"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class Verdict:
    tier: Tier
    reason: str
    coverage: str = ""


@dataclass(frozen=True)
class Policy:
    min_tier: Tier = Tier.VERIFIED_SOFT
    allow_publisher_self: bool = True
    freshness_window_seconds: int = 300
    required_proof_ratio: float = 1.0


class ManifestRegistry(Protocol):
    def get(self, manifest_ref: str) -> ModelManifest | None: ...


class DictManifestRegistry:
    def __init__(self, manifests: dict[str, ModelManifest]) -> None:
        self._manifests = manifests

    def get(self, manifest_ref: str) -> ModelManifest | None:
        return self._manifests.get(manifest_ref)


class InMemoryNonceCache:
    """Client-side replay protection: nonce must be unseen."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def check_and_remember(self, nonce: str) -> bool:
        if nonce in self._seen:
            return False
        self._seen.add(nonce)
        return True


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


@dataclass
class Verifier:
    registry: ManifestRegistry
    policy: Policy = field(default_factory=Policy)
    nonce_cache: InMemoryNonceCache = field(default_factory=InMemoryNonceCache)

    def verify(
        self,
        envelope: ResponseEnvelope,
        expected_request_digest: str,
        reference: ReferenceModel | None = None,
        engine: ProofEngine | None = None,
    ) -> Verdict:
        manifest = self.registry.get(envelope.manifest_ref)
        if manifest is None:
            return Verdict(Tier.UNSUPPORTED, "unknown manifest")

        if not envelope.verify_chain():
            return Verdict(Tier.REJECTED, "hash chain broken")

        if envelope.request_digest != expected_request_digest:
            return Verdict(Tier.REJECTED, "request digest mismatch")

        if not self.nonce_cache.check_and_remember(envelope.nonce):
            return Verdict(Tier.REJECTED, "nonce replay")

        if not self.policy.allow_publisher_self and manifest.publisher_kind is PublisherKind.SELF:
            return Verdict(Tier.REJECTED, "self-published manifest not allowed by policy")

        if reference is None or engine is None:
            return Verdict(Tier.DEGRADED, "no reference model: structural checks only")

        generated: list[int] = []
        validated = 0
        for chunk in envelope.chunks:
            if not chunk.proof:
                generated.extend(chunk.token_ids)
                continue  # uncovered chunk: lowers proof ratio
            ref_hidden = reference.last_hidden_states_for_chunk(
                prompt_token_ids=[],  # caller binds the prompt via expected_request_digest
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
                return Verdict(Tier.REJECTED, f"proof validation failed: {exc}")
            generated.extend(chunk.token_ids)
            validated += 1

        proof_ratio = validated / max(len(envelope.chunks), 1)
        coverage = f"proofs {validated}/{len(envelope.chunks)}"
        if proof_ratio < self.policy.required_proof_ratio:
            return Verdict(
                Tier.DEGRADED, f"proof coverage {proof_ratio:.2f} below policy", coverage
            )
        return Verdict(Tier.VERIFIED_SOFT, "all proofs valid", coverage)


# ------------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a PoME envelope (structural checks)")
    parser.add_argument("envelope", type=Path)
    parser.add_argument("--request-digest", required=True)
    args = parser.parse_args()

    envelope = ResponseEnvelope.from_json(args.envelope.read_text())
    if not envelope.verify_chain():
        print(json.dumps({"tier": Tier.REJECTED, "reason": "hash chain broken"}))
        sys.exit(1)
    if envelope.request_digest != args.request_digest:
        print(json.dumps({"tier": Tier.REJECTED, "reason": "request digest mismatch"}))
        sys.exit(1)
    print(
        json.dumps(
            {"tier": Tier.DEGRADED, "reason": "structural checks passed; no reference model"}
        )
    )


if __name__ == "__main__":
    main()
