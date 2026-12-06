"""Protocol negative test vectors.

Named attack scenarios the verifier must reject — every vector is a realistic
manipulation of an honestly produced envelope.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pome.envelope import ResponseEnvelope, request_digest
from pome.manifest import (
    ModelManifest,
    ProofProfile,
    PublisherKind,
    QuantizationSpec,
    WeightFile,
    _key_thumbprint,
    merkle_root,
)
from pome.proofs.naive import NaiveCongruenceEngine
from pome.verifier import DictManifestRegistry, Policy, Tier, Verifier

HonestFixture = tuple[ModelManifest, ResponseEnvelope, np.ndarray]


def _now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def honest() -> HonestFixture:
    manifest = _manifest()
    hidden = np.random.default_rng(0).normal(size=(16, 64)).astype(np.float32)
    env = _envelope(manifest, hidden, nonce="n1")
    return manifest, env, hidden


class _Ref:
    def __init__(self, hidden: np.ndarray) -> None:
        self._hidden = hidden
        self._offset = 0

    def last_hidden_states_for_chunk(
        self,
        prompt_token_ids: list[int],
        chunk_token_ids: tuple[int, ...],
        preceding_generated: list[int],
    ) -> np.ndarray:
        n = len(chunk_token_ids)
        rows = self._hidden[self._offset : self._offset + n]
        self._offset += n
        return rows


def _manifest() -> ModelManifest:
    private_key = Ed25519PrivateKey.generate()
    wf = (WeightFile(name="model.safetensors", size=128, sha256="aa" * 32),)
    m = ModelManifest(
        model_id="test/model",
        model_revision="rev1",
        weights_merkle_root=merkle_root(list(wf)),
        weights_files=wf,
        tokenizer_digest="bb" * 32,
        config_digest="cc" * 32,
        generation_config_digest="dd" * 32,
        quantization=QuantizationSpec(format="none", bits=16),
        proof_profile=ProofProfile(
            system="pome-naive",
            system_version="0.2",
            chunk_size=8,
            top_k=8,
            max_mismatch_ratio=0.15,
        ),
        publisher_kind=PublisherKind.SELF,
        publisher_key_id=_key_thumbprint(private_key.public_key()),
        created_at=_now_iso(),
    )
    m.sign(private_key)
    return m


def _envelope(manifest: ModelManifest, hidden: np.ndarray, nonce: str) -> ResponseEnvelope:
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    tokens = list(range(hidden.shape[0]))
    chunks = []
    for i in range(0, hidden.shape[0], engine.chunk_size):
        part = tokens[i : i + engine.chunk_size]
        chunks.append(
            (
                tuple(part),
                engine.commit_chunk(
                    hidden[i : i + engine.chunk_size], np.array(part, dtype=np.int64)
                ),
            )
        )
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


def _verifier(manifest: ModelManifest) -> Verifier:
    return Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
        policy=Policy(freshness_window_seconds=300),
    )


def _verify(manifest: ModelManifest, env: ResponseEnvelope, hidden: np.ndarray) -> Tier:
    return (
        _verifier(manifest)
        .verify(
            env,
            env.request_digest,
            _Ref(hidden),
            NaiveCongruenceEngine(chunk_size=8, top_k=8),
            prompt_token_ids=[99],
        )
        .tier
    )


def test_vector_weight_substitution(honest: HonestFixture) -> None:
    """Different model produced the answer: reference activations diverge."""
    manifest, env, _ = honest
    foreign = np.random.default_rng(1).normal(size=(16, 64)).astype(np.float32)
    assert _verify(manifest, env, foreign) == Tier.REJECTED


def test_vector_transcript_token_swap(honest: HonestFixture) -> None:
    """Claimed tokens altered AND hash chain recomputed: proof token commitment catches swap."""
    manifest, env, hidden = honest
    swapped = list(env.chunks[0].token_ids)
    swapped[0] = 777
    reassembled = ResponseEnvelope.assemble(
        manifest_ref=env.manifest_ref,
        request_digest=env.request_digest,
        chunks=[
            (tuple(swapped), env.chunks[0].proof),
            (env.chunks[1].token_ids, env.chunks[1].proof),
        ],
        nonce="n-swapped",
        engine_name=env.engine_name,
        engine_version=env.engine_version,
        engine_gpu=env.engine_gpu,
        issued_at=env.issued_at,
    )
    assert reassembled.verify_chain()
    verdict = _verifier(manifest).verify(
        reassembled,
        reassembled.request_digest,
        _Ref(hidden),
        NaiveCongruenceEngine(chunk_size=8, top_k=8),
        prompt_token_ids=[99],
    )
    assert verdict.tier == Tier.REJECTED
    assert "token commitment mismatch" in verdict.reason


def test_vector_replay(honest: HonestFixture) -> None:
    """Same envelope presented twice."""
    manifest, env, hidden = honest
    verifier = _verifier(manifest)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    first = verifier.verify(env, env.request_digest, _Ref(hidden), engine, prompt_token_ids=[99])
    second = verifier.verify(env, env.request_digest, _Ref(hidden), engine, prompt_token_ids=[99])
    assert first.tier == Tier.VERIFIED_SOFT
    assert second.tier == Tier.REJECTED


def test_vector_request_rebinding(honest: HonestFixture) -> None:
    """Envelope attached to a different request than was actually sent."""
    manifest, env, _ = honest
    verdict = _verifier(manifest).verify(env, request_digest([100], {"temperature": 1.0}))
    assert verdict.tier == Tier.REJECTED
