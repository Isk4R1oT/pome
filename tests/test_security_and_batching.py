"""Comprehensive security, proof-engine, and batching regression tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pome.attestation import AttestationBlock, StaticKeyBackend
from pome.canonical import canonical_json_bytes
from pome.envelope import ResponseEnvelope, request_digest
from pome.instrument import sglang_plugin, vllm_plugin
from pome.instrument._capture_store import CaptureStore
from pome.manifest import (
    ModelManifest,
    ProofProfile,
    PublisherKind,
    WeightFile,
    merkle_root,
)
from pome.proofs.base import ProofValidationError
from pome.proofs.naive import NaiveCongruenceEngine
from pome.proofs.projection import ProjectionEngine
from pome.proofs.toploc import ToplocEngine
from pome.receipts import ReceiptSigner, verify_receipt
from pome.registry import TransparencyLog
from pome.trajectory import GENESIS as TRAJ_GENESIS
from pome.trajectory import Trajectory, TrajectoryError
from pome.verifier import DictManifestRegistry, Policy, Tier, Verifier


def _now_iso(offset_seconds: int = 0) -> str:
    dt = datetime.now(tz=UTC) + timedelta(seconds=offset_seconds)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_manifest(
    tmp_path: Path,
    *,
    chunk_size: int = 8,
    top_k: int = 8,
) -> tuple[ModelManifest, Ed25519PrivateKey]:
    (tmp_path / "model.safetensors").write_bytes(b"weights" * 32)
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "generation_config.json").write_bytes(b"{}")
    pk = Ed25519PrivateKey.generate()
    manifest = ModelManifest.build(
        model_dir=tmp_path,
        model_id="test/model",
        model_revision="rev1",
        publisher_kind=PublisherKind.UPSTREAM,
        public_key=pk.public_key(),
        proof_profile=ProofProfile(
            system="pome-naive",
            system_version="0.2",
            chunk_size=chunk_size,
            top_k=top_k,
            max_mismatch_ratio=0.15,
        ),
    )
    manifest.sign(pk)
    return manifest, pk


# ------------------------------------------------------------------ crypto/protocol
def test_canonical_json_rejects_nan_and_normalizes_neg_zero() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("inf")})
    assert canonical_json_bytes({"x": -0.0}) == canonical_json_bytes({"x": 0.0})


def test_merkle_tree_no_odd_leaf_duplication_malleability() -> None:
    a = WeightFile("a.safetensors", 10, "11" * 32)
    b = WeightFile("b.safetensors", 20, "22" * 32)
    c = WeightFile("c.safetensors", 30, "33" * 32)
    # CVE-2012-2459: [A, B, C] must NOT equal [A, B, C, C]
    assert merkle_root([a, b, c]) != merkle_root([a, b, c, c])


def test_envelope_metadata_mutation_breaks_chain() -> None:
    env = ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        chunks=[((1, 2, 3), b"proof")],
        nonce="nonce-1",
        client_nonce="client-challenge-1",
        prev_ref=TRAJ_GENESIS,
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="RTX 4090",
        issued_at=_now_iso(),
    )
    assert env.verify_chain()
    for field_name, mutated in (
        ("nonce", "nonce-2"),
        ("client_nonce", "client-challenge-2"),
        ("issued_at", _now_iso(10)),
        ("prev_ref", "f" * 64),
    ):
        tampered = ResponseEnvelope(**{**env.__dict__, field_name: mutated})
        assert not tampered.verify_chain(), f"mutating {field_name} did not break chain"


def test_envelope_signature_and_verifier_enforcement(tmp_path: Path) -> None:
    manifest, pub_priv = _make_manifest(tmp_path)
    provider_priv = Ed25519PrivateKey.generate()
    hidden = np.random.default_rng(1).normal(size=(8, 64)).astype(np.float32)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    tokens = tuple(range(8))
    proof = engine.commit_chunk(hidden, np.array(tokens, dtype=np.int64))
    env = ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest=request_digest([10, 11], {"temperature": 0.0}),
        chunks=[(tokens, proof)],
        nonce="n-sig",
        client_nonce="cn-42",
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="RTX 4090",
        issued_at=_now_iso(),
    )
    env.sign(provider_priv)
    assert env.verify_signature(provider_priv.public_key())
    assert not env.verify_signature(Ed25519PrivateKey.generate().public_key())

    class _Ref:
        def last_hidden_states_for_chunk(
            self,
            prompt_token_ids: list[int],
            chunk_token_ids: tuple[int, ...],
            preceding_generated: list[int],
        ) -> np.ndarray:
            assert prompt_token_ids == [10, 11]
            return hidden

    verifier = Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
        trusted_publisher_keys={manifest.publisher_key_id: pub_priv.public_key()},
        policy=Policy(require_manifest_signature=True, require_envelope_signature=True),
    )
    ok = verifier.verify(
        env,
        env.request_digest,
        _Ref(),
        engine,
        prompt_token_ids=[10, 11],
        expected_client_nonce="cn-42",
        provider_public_key=provider_priv.public_key(),
    )
    assert ok.tier == Tier.VERIFIED_SOFT and ok.meets_policy

    # Wrong client_nonce -> REJECTED
    bad_cn = verifier.verify(
        env,
        env.request_digest,
        _Ref(),
        engine,
        prompt_token_ids=[10, 11],
        expected_client_nonce="wrong-nonce",
        provider_public_key=provider_priv.public_key(),
    )
    assert bad_cn.tier == Tier.REJECTED

    # Mismatched proof profile chunk_size -> REJECTED
    wrong_engine = NaiveCongruenceEngine(chunk_size=16, top_k=8)
    bad_prof = Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
    ).verify(env, env.request_digest, _Ref(), wrong_engine, prompt_token_ids=[10, 11])
    assert bad_prof.tier == Tier.REJECTED
    assert "chunk_size mismatch" in bad_prof.reason


def test_token_weighted_coverage_blocks_micro_chunk_stuffing(tmp_path: Path) -> None:
    """Stuffing 9 single-token proven chunks + 1 unproven 8-token chunk must NOT pass 0.90."""
    manifest, _ = _make_manifest(tmp_path, chunk_size=8, top_k=8)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(2).normal(size=(17, 64)).astype(np.float32)

    chunks: list[tuple[tuple[int, ...], bytes]] = []
    for i in range(9):
        p = engine.commit_chunk(hidden[i : i + 1], np.array([i], dtype=np.int64))
        chunks.append(((i,), p))
    # 10th chunk: 8 unproven tokens (nearly half the response!)
    chunks.append((tuple(range(9, 17)), b""))

    env = ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest="req",
        chunks=chunks,
        nonce="n-stuff",
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="RTX 4090",
        issued_at=_now_iso(),
    )

    class _Ref:
        def last_hidden_states_for_chunk(
            self,
            prompt_token_ids: list[int],
            chunk_token_ids: tuple[int, ...],
            preceding_generated: list[int],
        ) -> np.ndarray:
            start = len(preceding_generated)
            return hidden[start : start + len(chunk_token_ids)]

    verifier = Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
        policy=Policy(required_proof_ratio=0.90),
    )
    # Chunk ratio would be 9/10 = 0.90 (bypass!), but token ratio is 9/17 = 0.53 -> DEGRADED!
    verdict = verifier.verify(env, "req", _Ref(), engine, prompt_token_ids=[1])
    assert verdict.tier == Tier.DEGRADED
    assert verdict.meets_policy is False


def test_single_pass_reference_catches_last_token_forgery(tmp_path: Path) -> None:
    """Forging the final emitted token while keeping honest hidden states must be REJECTED."""
    manifest, _ = _make_manifest(tmp_path, chunk_size=8, top_k=8)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(3).normal(size=(4, 64)).astype(np.float32)
    forged_tokens = (10, 11, 12, 999)  # 999 is forged final token
    proof = engine.commit_chunk(hidden, np.array(forged_tokens, dtype=np.int64))
    env = ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest="req",
        chunks=[(forged_tokens, proof)],
        nonce="n-last",
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="RTX 4090",
        issued_at=_now_iso(),
    )

    class _SinglePassRef:
        def recompute_all(
            self, prompt_token_ids: list[int], generated_token_ids: list[int]
        ) -> np.ndarray:
            return hidden

        def verify_emitted_tokens(
            self, hidden_states: np.ndarray, generated_token_ids: list[int]
        ) -> None:
            expected = [10, 11, 12, 13]
            if generated_token_ids != expected:
                raise ProofValidationError("final token 999 not in lm_head top-k")

        def last_hidden_states_for_chunk(
            self,
            prompt_token_ids: list[int],
            chunk_token_ids: tuple[int, ...],
            preceding_generated: list[int],
        ) -> np.ndarray:
            return hidden

    verdict = Verifier(registry=DictManifestRegistry({manifest.digest(): manifest})).verify(
        env, "req", _SinglePassRef(), engine, prompt_token_ids=[1, 2]
    )
    assert verdict.tier == Tier.REJECTED
    assert "final token 999" in verdict.reason


def test_tier_full_requires_bound_chain_head(tmp_path: Path) -> None:
    manifest, _ = _make_manifest(tmp_path, chunk_size=8, top_k=8)
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(4).normal(size=(4, 64)).astype(np.float32)
    toks = (1, 2, 3, 4)
    proof = engine.commit_chunk(hidden, np.array(toks, dtype=np.int64))

    # Build envelope with attestation block whose bound_chain_head doesn't match -> stays SOFT
    att = {
        "nras_token": "tok",
        "tee_measurement": "meas",
        "evidence": "ev",
        "bound_chain_head": "wrong",
    }
    env = ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest="req",
        chunks=[(toks, proof)],
        nonce="n-att",
        engine_name="vllm",
        engine_version="0.25.0",
        engine_gpu="H100",
        issued_at=_now_iso(),
        attestation=att,
    )
    blk = AttestationBlock("tok", "meas", "ev", bound_chain_head="wrong")
    backend = StaticKeyBackend(trusted_prefix=blk.digest()[:8])

    class _Ref:
        def last_hidden_states_for_chunk(
            self,
            prompt_token_ids: list[int],
            chunk_token_ids: tuple[int, ...],
            preceding_generated: list[int],
        ) -> np.ndarray:
            return hidden

    verdict = Verifier(
        registry=DictManifestRegistry({manifest.digest(): manifest}),
        attestation_backend=backend,
    ).verify(env, "req", _Ref(), engine, prompt_token_ids=[1])
    assert verdict.tier == Tier.VERIFIED_SOFT  # unbound attestation must not upgrade to FULL


# ------------------------------------------------------------------ proof engines
def test_naive_set_based_rank_tie_and_negative_outliers() -> None:
    """A single rank-8/9 flip must count as 1 mismatch, NOT 8/8; negative outliers captured."""
    engine = NaiveCongruenceEngine(chunk_size=4, top_k=8, max_mismatch_ratio=0.15)
    hs = np.zeros((4, 32), dtype=np.float32)
    for r in range(4):
        hs[r, :8] = np.array([-10.0, 9.0, -8.0, 7.0, -6.0, 5.0, -4.0, 3.0])
        hs[r, 8] = 2.99  # rank-9 near tie
    toks = np.array([1, 2, 3, 4], dtype=np.int64)
    proof = engine.commit_chunk(hs, toks)

    # Perturb rank-9 slightly above rank-8 on row 0 -> only 1/32 mismatch (3.1% < 15%)
    hs_drift = hs.copy()
    hs_drift[0, 8] = 3.01
    engine.validate_chunk(proof, hs_drift, toks)


def test_naive_small_hidden_dim_less_than_topk() -> None:
    engine = NaiveCongruenceEngine(chunk_size=4, top_k=8)
    hs = np.random.default_rng(5).normal(size=(2, 4)).astype(np.float32)
    toks = np.array([10, 20], dtype=np.int64)
    proof = engine.commit_chunk(hs, toks)
    engine.validate_chunk(proof, hs, toks)


def test_toploc_engine_fail_closed_and_token_binding() -> None:
    """ToplocEngine must fail closed on missing result fields, null proofs, and token swaps."""

    class _FakePoly:
        def __init__(self, coeffs: list[int]) -> None:
            self.coeffs = coeffs

        def to_bytes(self) -> bytes:
            return bytes(self.coeffs)

        @classmethod
        def from_bytes(cls, b: bytes) -> _FakePoly:
            return cls(list(b))

    def _build(acts: list[Any], **kw: Any) -> list[_FakePoly]:
        return [_FakePoly([1, 2, 3, 4])]

    def _verify_ok(acts: list[Any], polys: list[Any], **kw: Any) -> list[Any]:
        return [SimpleNamespace(exp_mismatches=2, mant_err_mean=1.0, mant_err_median=1.0)]

    def _verify_missing_attr(acts: list[Any], polys: list[Any], **kw: Any) -> list[Any]:
        return [SimpleNamespace(exp_intersections=0)]  # renamed upstream attribute!

    eng = ToplocEngine(
        chunk_size=8, topk=128, _build_fn=_build, _verify_fn=_verify_ok, _proof_cls=_FakePoly
    )
    hs = np.ones((4, 16), dtype=np.float32)
    toks = np.array([1, 2, 3, 4], dtype=np.int64)
    # bypass torch dependency in unit test by stubbing _as_bf16_list
    eng._as_bf16_list = lambda arr: [arr]  # type: ignore[method-assign]

    proof = eng.commit_chunk(hs, toks)
    eng.validate_chunk(proof, hs, toks)

    # Token swap MUST be caught even though fake verify returns ok
    with pytest.raises(ProofValidationError, match="token commitment mismatch"):
        eng.validate_chunk(proof, hs, np.array([1, 2, 3, 999], dtype=np.int64))

    # Missing attribute in upstream result MUST fail closed (NOT default to 0!)
    eng_broken = ToplocEngine(
        chunk_size=8,
        topk=128,
        _build_fn=_build,
        _verify_fn=_verify_missing_attr,
        _proof_cls=_FakePoly,
    )
    eng_broken._as_bf16_list = lambda arr: [arr]  # type: ignore[method-assign]
    with pytest.raises(ProofValidationError, match="missing required field"):
        eng_broken.validate_chunk(proof, hs, toks)


def test_projection_engine_requires_seed_and_validates() -> None:
    with pytest.raises(ValueError, match="manifest_seed"):
        ProjectionEngine(manifest_seed="")
    eng = ProjectionEngine(manifest_seed="m" * 64, chunk_size=4, n_projections=16, hidden_dim=32)
    hs = np.random.default_rng(9).normal(size=(4, 32)).astype(np.float32)
    toks = np.array([1, 2, 3, 4], dtype=np.int64)
    proof = eng.commit_chunk(hs, toks)
    eng.validate_chunk(proof, hs, toks)
    foreign = np.random.default_rng(10).normal(size=(4, 32)).astype(np.float32)
    with pytest.raises(ProofValidationError):
        eng.validate_chunk(proof, foreign, toks)


# ------------------------------------------------------------------ receipts/registry/trajectory
def test_receipt_signs_attester_and_transparency_log_hashes_jws() -> None:
    signer = ReceiptSigner()
    r = signer.issue(
        "m" * 64, "rq", "rs", "VERIFIED-SOFT", "tokens 8/8", "prov", attester="auditor-1"
    )
    assert verify_receipt(r, signer.public_key)
    tampered = type(r)(**{**r.__dict__, "attester": "spoofed"})
    assert not verify_receipt(tampered, signer.public_key)

    log = TransparencyLog()
    log.register("d" * 64, "jws-original")
    assert log.verify_chain()
    with pytest.raises(ValueError, match="conflicting manifest_jws"):
        log.register("d" * 64, "jws-hijacked")


def test_trajectory_rejects_tampered_prev_ref() -> None:
    e1 = ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest="r1",
        chunks=[((1, 2), b"p")],
        nonce="n1",
        engine_name="e",
        engine_version="1",
        engine_gpu="g",
        issued_at=_now_iso(),
        prev_ref=TRAJ_GENESIS,
    )
    e2 = ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest="r2",
        chunks=[((3, 4), b"p")],
        nonce="n2",
        engine_name="e",
        engine_version="1",
        engine_gpu="g",
        issued_at=_now_iso(),
        prev_ref="unrelated",
    )
    # Attacker tries to splice e2 onto e1 by rewriting prev_ref in JSON without re-chaining
    spliced = ResponseEnvelope(**{**e2.__dict__, "prev_ref": e1.chain_head})
    t = Trajectory()
    t.append(e1)
    with pytest.raises(TrajectoryError, match="internal hash chain"):
        t.append(spliced)


# ------------------------------------------------------------------ batching/plugins
def test_sglang_plan_mixed_and_zero_extend_filtered() -> None:
    slots = np.array([10, 20, 30], dtype=np.int64)
    # Zero extend_len (full prefix cache hit) must be skipped instead of producing -1 -> 0 theft
    res = sglang_plugin._plan_rows("MIXED", slots, [0, 5, 1], 1)
    assert res is not None
    gather_idx, row_slot = res
    assert gather_idx.tolist() == [4, 5]
    assert row_slot.tolist() == [20, 30]


def test_vllm_plugin_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POME_ENABLE", raising=False)
    monkeypatch.setattr(vllm_plugin, "_REGISTERED", False)
    vllm_plugin.register()
    assert vllm_plugin._REGISTERED is False  # did not activate without POME_ENABLE=1


def test_capture_store_bounded_eviction_and_identical_prompt_isolation(tmp_path: Path) -> None:
    store = CaptureStore(capture_dir=tmp_path, max_streams=2, idle_evict_seconds=0.0)
    store.record_prompt("req-1", [1, 2, 3])
    store.record_prompt("req-2", [1, 2, 3])  # identical prompt!
    s1 = store.ingest_row("req-1", np.ones(4, dtype=np.float32), pos=2)
    s2 = store.ingest_row("req-2", np.full(4, 2.0, dtype=np.float32), pos=2)
    store.flush_stream(s1)
    store.flush_stream(s2)
    assert np.allclose(np.load(tmp_path / "req-1.npy"), 1.0)
    assert np.allclose(np.load(tmp_path / "req-2.npy"), 2.0)

    # Adding 3rd stream evicts oldest (max_streams=2 -> bounded RAM)
    store.ingest_row("req-3", np.full(4, 3.0, dtype=np.float32), pos=2)
    assert len(store._streams) == 2
    assert "req-1" not in store._streams
