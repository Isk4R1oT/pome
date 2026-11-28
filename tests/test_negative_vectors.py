"""Protocol negative test vectors.

Named attack scenarios the verifier must reject — the PoME analog of
FlashProve's protocol-toy-false-files. Every vector is a realistic
manipulation of an honestly produced envelope, not a synthetic malformed one.
"""

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pome.envelope import ResponseEnvelope, request_digest
from pome.manifest import ModelManifest, ProofProfile, PublisherKind, QuantizationSpec
from pome.proofs.naive import NaiveCongruenceEngine
from pome.verifier import DictManifestRegistry, Tier, Verifier

HonestFixture = tuple[ModelManifest, ResponseEnvelope, np.ndarray]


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
    m = ModelManifest(
        model_id="test/model",
        model_revision="rev1",
        weights_merkle_root="aa" * 32,
        weights_files=(),
        tokenizer_digest="bb" * 32,
        config_digest="cc" * 32,
        generation_config_digest="dd" * 32,
        quantization=QuantizationSpec(format="none", bits=16),
        proof_profile=ProofProfile.default(),
        publisher_kind=PublisherKind.SELF,
        publisher_key_id="k" * 16,
        created_at="2026-11-23T00:00:00Z",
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
        engine_version="0.32.0",
        engine_gpu="RTX 4090",
        issued_at="2026-11-23T00:00:01Z",
    )


def _verifier(manifest: ModelManifest) -> Verifier:
    return Verifier(registry=DictManifestRegistry({manifest.digest(): manifest}))


def _verify(manifest: ModelManifest, env: ResponseEnvelope, hidden: np.ndarray) -> Tier:
    return (
        _verifier(manifest)
        .verify(env, env.request_digest, _Ref(hidden), NaiveCongruenceEngine(chunk_size=8, top_k=8))
        .tier
    )


def test_vector_weight_substitution(honest: HonestFixture) -> None:
    """Different model produced the answer: reference activations diverge."""
    manifest, env, _ = honest
    foreign = np.random.default_rng(1).normal(size=(16, 64)).astype(np.float32)
    assert _verify(manifest, env, foreign) == Tier.REJECTED


def test_vector_transcript_token_swap(honest: HonestFixture) -> None:
    """Claimed tokens altered in transit with proofs copied as-is."""
    manifest, env, hidden = honest
    swapped = list(env.chunks[0].token_ids)
    swapped[0] = 777
    chunk0 = type(env.chunks[0])(
        index=0,
        token_ids=tuple(swapped),
        proof=env.chunks[0].proof,
        prev_digest=env.chunks[0].prev_digest,
    )
    reassembled = ResponseEnvelope(
        manifest_ref=env.manifest_ref,
        request_digest=env.request_digest,
        chunks=(chunk0, *env.chunks[1:]),
        issued_at=env.issued_at,
        nonce=env.nonce,
        tier_hint=env.tier_hint,
        engine_name=env.engine_name,
        engine_version=env.engine_version,
        engine_gpu=env.engine_gpu,
    )
    # hash chain is intact (chunk0 keeps its committed digest), but the token
    # commitment inside the proof must catch the swap during validation.
    assert _verify(manifest, reassembled, hidden) == Tier.REJECTED


def test_vector_replay(honest: HonestFixture) -> None:
    """Same envelope presented twice."""
    manifest, env, hidden = honest
    verifier = _verifier(manifest)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    first = verifier.verify(env, env.request_digest, _Ref(hidden), engine)
    second = verifier.verify(env, env.request_digest, _Ref(hidden), engine)
    assert first.tier != Tier.REJECTED
    assert second.tier == Tier.REJECTED


def test_vector_request_rebinding(honest: HonestFixture) -> None:
    """Envelope attached to a different request than was actually sent."""
    manifest, env, _ = honest
    verdict = _verifier(manifest).verify(env, request_digest([100], {"temperature": 1.0}))
    assert verdict.tier == Tier.REJECTED
