from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pome.envelope import ResponseEnvelope, request_digest
from pome.manifest import ModelManifest, ProofProfile, PublisherKind
from pome.proofs.naive import NaiveCongruenceEngine
from pome.verifier import (
    DictManifestRegistry,
    Policy,
    Tier,
    Verifier,
)


def _now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def signed_manifest(tmp_path: Path) -> ModelManifest:
    (tmp_path / "model.safetensors").write_bytes(b"shard" * 100)
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "generation_config.json").write_bytes(b"{}")
    private_key = Ed25519PrivateKey.generate()
    manifest = ModelManifest.build(
        model_dir=tmp_path,
        model_id="test/model",
        model_revision="rev1",
        publisher_kind=PublisherKind.SELF,
        public_key=private_key.public_key(),
        proof_profile=ProofProfile(
            system="pome-naive",
            system_version="0.2",
            chunk_size=8,
            top_k=8,
            max_mismatch_ratio=0.15,
        ),
    )
    manifest.sign(private_key)
    return manifest


class FakeReference:
    """Serves precomputed hidden-state chunks instead of running a model."""

    def __init__(self, hidden: np.ndarray) -> None:
        self._hidden = hidden
        self._offset = 0
        self.seen_prompts: list[list[int]] = []

    def last_hidden_states_for_chunk(
        self,
        prompt_token_ids: list[int],
        chunk_token_ids: tuple[int, ...],
        preceding_generated: list[int],
    ) -> np.ndarray:
        self.seen_prompts.append(list(prompt_token_ids))
        n = len(chunk_token_ids)
        rows = self._hidden[self._offset : self._offset + n]
        self._offset += n
        return rows


def _build_envelope(manifest: ModelManifest, hidden: np.ndarray, nonce: str) -> ResponseEnvelope:
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    tokens = list(range(hidden.shape[0]))
    chunks = []
    for i in range(0, hidden.shape[0], engine.chunk_size):
        part = tokens[i : i + engine.chunk_size]
        hs = hidden[i : i + engine.chunk_size]
        chunks.append((tuple(part), engine.commit_chunk(hs, np.array(part, dtype=np.int64))))
    return ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest=request_digest([99], {"temperature": 0.0}),
        chunks=chunks,
        nonce=nonce,
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="RTX 4090",
        issued_at=_now_iso(),
    )


def _verifier(manifest: ModelManifest, **policy_kwargs: object) -> Verifier:
    return Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
        policy=Policy(**policy_kwargs),  # type: ignore[arg-type]
    )


def test_verified_soft(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(16, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    ref = FakeReference(hidden)
    verdict = _verifier(signed_manifest).verify(
        env,
        env.request_digest,
        ref,
        NaiveCongruenceEngine(chunk_size=8, top_k=8),
        prompt_token_ids=[99],
    )
    assert verdict.tier == Tier.VERIFIED_SOFT
    assert verdict.meets_policy is True
    assert ref.seen_prompts == [[99], [99]]


def test_unknown_manifest_unsupported(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    env = ResponseEnvelope.from_json(env.to_json())
    object.__setattr__(env, "manifest_ref", "f" * 64)
    verdict = _verifier(signed_manifest).verify(env, env.request_digest)
    assert verdict.tier == Tier.UNSUPPORTED


def test_request_mismatch_rejected(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    verdict = _verifier(signed_manifest).verify(env, request_digest([100], {}))
    assert verdict.tier == Tier.REJECTED


def test_nonce_replay_rejected(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="same-nonce")
    verifier = _verifier(signed_manifest)
    first = verifier.verify(env, env.request_digest)
    replayed = verifier.verify(env, env.request_digest)
    assert first.tier != Tier.REJECTED
    assert replayed.tier == Tier.REJECTED


def test_model_substitution_rejected(signed_manifest: ModelManifest) -> None:
    server_hidden = np.random.default_rng(0).normal(size=(16, 64)).astype(np.float32)
    reference_hidden = np.random.default_rng(7).normal(size=(16, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, server_hidden, nonce="n1")
    verdict = _verifier(signed_manifest).verify(
        env,
        env.request_digest,
        FakeReference(reference_hidden),
        NaiveCongruenceEngine(chunk_size=8, top_k=8),
        prompt_token_ids=[99],
    )
    assert verdict.tier == Tier.REJECTED


def test_self_publisher_policy(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    verdict = _verifier(signed_manifest, allow_publisher_self=False).verify(env, env.request_digest)
    assert verdict.tier == Tier.REJECTED


def test_no_reference_degraded(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    verdict = _verifier(signed_manifest).verify(env, env.request_digest)
    assert verdict.tier == Tier.DEGRADED
    assert verdict.meets_policy is False


def test_partial_coverage_degraded(signed_manifest: ModelManifest) -> None:
    hidden = np.random.default_rng(0).normal(size=(16, 64)).astype(np.float32)
    env = _build_envelope(signed_manifest, hidden, nonce="n1")
    stripped = ResponseEnvelope.assemble(
        manifest_ref=env.manifest_ref,
        request_digest=env.request_digest,
        chunks=[
            (env.chunks[0].token_ids, env.chunks[0].proof),
            (env.chunks[1].token_ids, b""),
        ],
        nonce="n2",
        engine_name=env.engine_name,
        engine_version=env.engine_version,
        engine_gpu=env.engine_gpu,
        issued_at=env.issued_at,
    )
    verdict = _verifier(signed_manifest).verify(
        stripped,
        stripped.request_digest,
        FakeReference(hidden),
        NaiveCongruenceEngine(chunk_size=8, top_k=8),
        prompt_token_ids=[99],
    )
    assert verdict.tier == Tier.DEGRADED
