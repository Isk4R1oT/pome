"""Tests for PoLE (Proof of Layer Execution) — zero-storage, single-node, co-residency-proof."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from pome.layer_audit import (
    NumpyTransformerProver,
    ShardedSafetensorsStore,
    TransformerArchConfig,
    build_layer_commitment,
    derive_layer_challenge,
    make_synthetic_transformer_weights,
    open_layer_audit,
    verify_layer_audit,
)
from pome.porw import (
    HttpRangeReader,
    LocalFileRangeReader,
    ResidencyChallenge,
    SafetensorsIndex,
    prove_residency,
    verify_residency,
    write_safetensors,
)


def _build_sharded_model(
    tmp_path: Path,
    cfg: TransformerArchConfig,
    seed: int = 7,
    dtype: str = "BF16",
) -> tuple[dict[str, np.ndarray], list[Path]]:
    weights = make_synthetic_transformer_weights(cfg, seed=seed)
    items = list(weights.items())
    mid = len(items) // 2
    shard0 = tmp_path / "model-00001-of-00002.safetensors"
    shard1 = tmp_path / "model-00002-of-00002.safetensors"
    write_safetensors(shard0, {k: (v, dtype) for k, v in items[:mid]})
    write_safetensors(shard1, {k: (v, dtype) for k, v in items[mid:]})
    return weights, [shard0, shard1]


def _load_local_store(shard_paths: list[Path]) -> ShardedSafetensorsStore:
    pairs = []
    for p in shard_paths:
        reader = LocalFileRangeReader(p)
        idx = SafetensorsIndex.from_reader(reader)
        pairs.append((idx, reader))
    return ShardedSafetensorsStore(pairs)


def test_pole_honest_multishard_bf16_gqa_qknorm(tmp_path: Path) -> None:
    """Honest Qwen3-style model (GQA + RoPE + QK-norm + BF16 + 2 shards) passes with 0 GB store."""
    cfg = TransformerArchConfig(
        num_hidden_layers=4,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        qk_norm=True,
    )
    weights, shards = _build_sharded_model(tmp_path, cfg, seed=11, dtype="BF16")
    store = _load_local_store(shards)
    prover = NumpyTransformerProver(cfg, weights)

    prompt = [3, 17, 5, 29]
    generated = prover.generate_greedy(prompt, max_new_tokens=5)
    seq = prompt + generated[:-1]
    trace = prover.forward_with_trace(seq)

    commitment = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=prompt,
        generated_token_ids=generated,
        trace=trace,
        client_nonce="cn-1",
    )
    challenge = derive_layer_challenge(
        commitment, cfg, num_row_probes=8, num_embed_probes=3, num_logit_probes=3, num_neg_vocab=8
    )
    opening = open_layer_audit(commitment, challenge, trace)
    verdict = verify_layer_audit(
        commitment, challenge, opening, cfg, store, require_greedy_dominance=True
    )
    assert verdict.passed, verdict.reason
    assert verdict.checks_passed > 10
    total_model_bytes = sum(p.stat().st_size for p in shards)
    assert verdict.bytes_fetched < total_model_bytes


def test_pole_defeats_coresidency_ghost_attack(tmp_path: Path) -> None:
    """Adversary holds BOTH target model (passing PoRW!) and ghost model in VRAM,
    serves user prompt from ghost model -> caught 100% by PoLE with 0 GB verifier."""
    cfg = TransformerArchConfig(
        num_hidden_layers=4,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
    )
    target_weights, shards = _build_sharded_model(tmp_path, cfg, seed=100, dtype="BF16")
    ghost_weights = make_synthetic_transformer_weights(cfg, seed=999)

    # Step 1: Adversary passes PoRW using the co-resident target weights in VRAM!
    from pome.porw import NumpyWeightProvider

    r0 = LocalFileRangeReader(shards[0])
    idx0 = SafetensorsIndex.from_reader(r0)
    two_d = [k for k, s in idx0.tensors.items() if s.ndim == 2][:2]
    porw_ch = ResidencyChallenge(
        "m" * 64, "seed" * 8, tuple(two_d), num_openings=8, max_latency_ms=5000.0
    )
    porw_proof = prove_residency(porw_ch, idx0, NumpyWeightProvider(target_weights))
    assert verify_residency(porw_ch, porw_proof, idx0, r0).passed

    # Step 2: Adversary serves the user prompt from the co-resident GHOST model
    ghost_prover = NumpyTransformerProver(cfg, ghost_weights)
    prompt = [1, 2, 3, 4]
    generated = ghost_prover.generate_greedy(prompt, max_new_tokens=4)
    ghost_trace = ghost_prover.forward_with_trace(prompt + generated[:-1])

    commitment = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=prompt,
        generated_token_ids=generated,
        trace=ghost_trace,
    )
    challenge = derive_layer_challenge(commitment, cfg, num_row_probes=8)
    opening = open_layer_audit(commitment, challenge, ghost_trace)

    # Step 3: 0-GB CPU Verifier audits against target shards -> CAUGHT IMMEDIATELY!
    store = _load_local_store(shards)
    verdict = verify_layer_audit(commitment, challenge, opening, cfg, store)
    assert not verdict.passed


def test_pole_catches_fake_post_challenge_opening_and_last_token_forgery(tmp_path: Path) -> None:
    cfg = TransformerArchConfig(
        num_hidden_layers=3,
        hidden_size=24,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=48,
    )
    weights, shards = _build_sharded_model(tmp_path, cfg, seed=21, dtype="F32")
    prover = NumpyTransformerProver(cfg, weights)
    prompt = [2, 8, 12]
    generated = prover.generate_greedy(prompt, max_new_tokens=4)
    trace = prover.forward_with_trace(prompt + generated[:-1])

    # 1. Tamper H_out after commitment -> Merkle root check fails
    commitment = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=prompt,
        generated_token_ids=generated,
        trace=trace,
    )
    challenge = derive_layer_challenge(commitment, cfg, num_row_probes=6)
    opening = open_layer_audit(commitment, challenge, trace)
    tampered_h_out = opening.h_out.copy()
    tampered_h_out[0, 0] += 5.0
    bad_opening = type(opening)(**{**opening.__dict__, "h_out": tampered_h_out})
    v1 = verify_layer_audit(commitment, challenge, bad_opening, cfg, _load_local_store(shards))
    assert not v1.passed
    assert "committed root" in v1.reason

    # 2. Forge final emitted token `generated[-1]` while keeping honest activations
    forged_gen = [*generated[:-1], (generated[-1] + 1) % cfg.vocab_size]
    forged_commit = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=prompt,
        generated_token_ids=forged_gen,
        trace=trace,
    )
    # Test with full vocab sampled as negatives so greedy dominance deterministically catches swap
    forged_ch = derive_layer_challenge(
        forged_commit, cfg, num_row_probes=6, num_neg_vocab=cfg.vocab_size
    )
    assert (len(forged_gen) - 1) in forged_ch.logit_gen_positions
    forged_open = open_layer_audit(forged_commit, forged_ch, trace)
    v2 = verify_layer_audit(
        forged_commit,
        forged_ch,
        forged_open,
        cfg,
        _load_local_store(shards),
        require_greedy_dominance=True,
    )
    assert not v2.passed
    assert "greedy violation" in v2.reason


def test_pole_over_real_http_206_range_server(tmp_path: Path) -> None:
    """0-GB verifier validates full Transformer layer execution over live HTTP 206 Range."""
    cfg = TransformerArchConfig(
        num_hidden_layers=2,
        hidden_size=24,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=48,
        tie_word_embeddings=True,
    )
    weights = make_synthetic_transformer_weights(cfg, seed=55)
    shard_path = tmp_path / "model.safetensors"
    write_safetensors(shard_path, {k: (v, "BF16") for k, v in weights.items()})
    blob = shard_path.read_bytes()

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng_hdr = self.headers.get("Range")
            assert rng_hdr and rng_hdr.startswith("bytes=")
            start_s, end_s = rng_hdr.removeprefix("bytes=").split("-")
            start, end = int(start_s), int(end_s)
            part = blob[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reader = HttpRangeReader(f"http://127.0.0.1:{port}/model.safetensors")
        idx = SafetensorsIndex.from_reader(reader)
        store = ShardedSafetensorsStore([(idx, reader)])

        prover = NumpyTransformerProver(cfg, weights)
        prompt = [4, 9, 15]
        generated = prover.generate_greedy(prompt, max_new_tokens=3)
        trace = prover.forward_with_trace(prompt + generated[:-1])
        commitment = build_layer_commitment(
            manifest_ref="m" * 64,
            request_digest="r" * 64,
            prompt_token_ids=prompt,
            generated_token_ids=generated,
            trace=trace,
        )
        challenge = derive_layer_challenge(commitment, cfg, num_row_probes=6)
        opening = open_layer_audit(commitment, challenge, trace)
        verdict = verify_layer_audit(
            commitment, challenge, opening, cfg, store, require_greedy_dominance=True
        )
        assert verdict.passed, verdict.reason
        assert verdict.bytes_fetched < len(blob)
    finally:
        server.shutdown()
        server.server_close()
