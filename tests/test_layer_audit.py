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
            commitment,
            challenge,
            opening,
            cfg,
            store,
            max_rel_rms=0.010,
            require_greedy_dominance=True,
        )
        assert verdict.passed, verdict.reason
        assert verdict.bytes_fetched < len(blob)
    finally:
        server.shutdown()
        server.server_close()


def test_pole_sparse_moe_and_fused_qkv_and_post_norm(tmp_path: Path) -> None:
    """Zero-storage PoLE verifies Sparse MoE (PoLE-MoE), fused QKV/GateUp, and Post-Norm."""
    from pome.layer_audit import LayerTrace, MoeTokenOpening, causal_gqa_attention, rms_norm, silu

    cfg = TransformerArchConfig(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=12,
        norm_topk_prob=True,
    )
    rng = np.random.default_rng(123)
    hd = cfg.resolved_head_dim
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd
    w: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0, 0.2, (cfg.vocab_size, 16)).astype(np.float32),
        "model.norm.weight": np.ones(16, dtype=np.float32),
        "lm_head.weight": rng.normal(0, 0.2, (cfg.vocab_size, 16)).astype(np.float32),
    }
    for l_idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{l_idx}"
        w[f"{p}.input_layernorm.weight"] = np.ones(16, dtype=np.float32)
        w[f"{p}.post_attention_layernorm.weight"] = np.ones(16, dtype=np.float32)
        w[f"{p}.self_attn.qkv_proj.weight"] = rng.normal(0, 0.1, (q_dim + 2 * kv_dim, 16)).astype(
            np.float32
        )
        w[f"{p}.self_attn.o_proj.weight"] = rng.normal(0, 0.1, (16, q_dim)).astype(np.float32)
        w[f"{p}.mlp.gate.weight"] = rng.normal(0, 0.3, (cfg.num_experts, 16)).astype(np.float32)
        for e in range(cfg.num_experts):
            w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = rng.normal(0, 0.1, (12, 16)).astype(
                np.float32
            )
            w[f"{p}.mlp.experts.{e}.up_proj.weight"] = rng.normal(0, 0.1, (12, 16)).astype(
                np.float32
            )
            w[f"{p}.mlp.experts.{e}.down_proj.weight"] = rng.normal(0, 0.1, (16, 12)).astype(
                np.float32
            )

    shard = tmp_path / "moe.safetensors"
    write_safetensors(shard, {k: (v, "F32") for k, v in w.items()})
    store = _load_local_store([shard])

    seq = [2, 5, 7, 11]
    h = w["model.embed_tokens.weight"][seq]
    states = [h.copy()]
    qs, ks, vs, a_outs, m_mids, moe_ops = [], [], [], [], [], []
    for l_idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{l_idx}"
        u_a = rms_norm(h, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
        qkv = (u_a @ w[f"{p}.self_attn.qkv_proj.weight"].T).astype(np.float32)
        q = qkv[:, :q_dim]
        k = qkv[:, q_dim : q_dim + kv_dim]
        v = qkv[:, q_dim + kv_dim :]
        ctx = causal_gqa_attention(q, k, v, cfg)
        ao = (ctx @ w[f"{p}.self_attn.o_proj.weight"].T).astype(np.float32)
        h_mid = (h + ao).astype(np.float32)
        u_m = rms_norm(h_mid, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
        rl = u_m @ w[f"{p}.mlp.gate.weight"].T
        rl_s = rl - np.max(rl, axis=-1, keepdims=True)
        rp = np.exp(rl_s) / np.sum(np.exp(rl_s), axis=-1, keepdims=True)
        h_next = h_mid.copy()
        pos_map: dict[int, MoeTokenOpening] = {}
        for pos in range(len(seq)):
            top_e = tuple(int(x) for x in np.argsort(-rp[pos])[:2].tolist())
            raw_w = np.array([rp[pos, e] for e in top_e], dtype=np.float64)
            norm_w = tuple(float(x) for x in (raw_w / np.sum(raw_w)).tolist())
            mids = []
            for slot_k, eid in enumerate(top_e):
                g_v = u_m[pos] @ w[f"{p}.mlp.experts.{eid}.gate_proj.weight"].T
                u_v = u_m[pos] @ w[f"{p}.mlp.experts.{eid}.up_proj.weight"].T
                mid_k = (silu(g_v.astype(np.float32)) * u_v.astype(np.float32)).astype(np.float32)
                mids.append(mid_k)
                h_next[pos] += float(norm_w[slot_k]) * (
                    mid_k @ w[f"{p}.mlp.experts.{eid}.down_proj.weight"].T
                )
            pos_map[pos] = MoeTokenOpening(pos, top_e, norm_w, np.stack(mids))
        h = h_next.astype(np.float32)
        states.append(h.copy())
        qs.append(q)
        ks.append(k)
        vs.append(v)
        a_outs.append(ao)
        m_mids.append(np.empty((0, 0), dtype=np.float32))
        moe_ops.append(pos_map)

    fn = rms_norm(h, w["model.norm.weight"], cfg.rms_norm_eps)
    logits = (fn @ w["lm_head.weight"].T).astype(np.float32)
    gen = [int(np.argmax(logits[2])), int(np.argmax(logits[3]))]
    trace = LayerTrace(states, fn, qs, ks, vs, a_outs, m_mids, logits, layer_moe_openings=moe_ops)
    commit = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=[2, 5, 7],
        generated_token_ids=[11, gen[1]],
        trace=trace,
    )
    ch = derive_layer_challenge(commit, cfg, num_row_probes=4)
    op = open_layer_audit(commit, ch, trace)
    res = verify_layer_audit(commit, ch, op, cfg, store, require_greedy_dominance=False)
    assert res.passed, res.reason

    # Negative check: swap an unrouted expert into MoeTokenOpening -> REJECTED
    bad_mo = op.moe_openings[0]
    wrong_eid = next(e for e in range(cfg.num_experts) if e not in bad_mo.expert_ids)
    forged_mo = MoeTokenOpening(
        bad_mo.seq_pos,
        (wrong_eid, bad_mo.expert_ids[1]),
        bad_mo.expert_weights,
        bad_mo.expert_mids,
    )
    bad_op = type(op)(**{**op.__dict__, "moe_openings": (forged_mo, *op.moe_openings[1:])})
    res_bad = verify_layer_audit(commit, ch, bad_op, cfg, store, require_greedy_dominance=False)
    assert not res_bad.passed


def test_pole_rejects_adaptive_lstsq_forgery(tmp_path: Path) -> None:
    """Phase-2 Fiat-Shamir blocks adaptive `lstsq` forgery over unchallenged columns."""
    from pome.layer_audit import LayerTrace, causal_gqa_attention, rms_norm, silu

    cfg = TransformerArchConfig(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=40,
    )
    weights = make_synthetic_transformer_weights(cfg, seed=77)
    shard = tmp_path / "dense.safetensors"
    write_safetensors(shard, {k: (v, "F32") for k, v in weights.items()})
    store = _load_local_store([shard])

    # Adversary commits random ghost layer boundary states (except true embed_tokens at layer 0)
    rng = np.random.default_rng(999)
    prompt = [3, 8, 12]
    seq = [3, 8, 12, 5]
    s_len = len(seq)
    h0 = weights["model.embed_tokens.weight"][seq].copy()
    h1_ghost = rng.normal(0, 0.3, (s_len, cfg.hidden_size)).astype(np.float32)
    h2_ghost = rng.normal(0, 0.3, (s_len, cfg.hidden_size)).astype(np.float32)
    fn_ghost = rms_norm(h2_ghost, weights["model.norm.weight"], cfg.rms_norm_eps)
    logits_ghost = (fn_ghost @ weights["lm_head.weight"].T).astype(np.float32)
    g_ids = [5, int(np.argmax(logits_ghost[-1]))]

    dummy_q = np.zeros((s_len, 32), dtype=np.float32)
    dummy_kv = np.zeros((s_len, 16), dtype=np.float32)
    dummy_mid = np.zeros((s_len, 64), dtype=np.float32)
    ghost_trace = LayerTrace(
        layer_states=[h0, h1_ghost, h2_ghost],
        final_norm=fn_ghost,
        layer_q=[dummy_q, dummy_q],
        layer_k=[dummy_kv, dummy_kv],
        layer_v=[dummy_kv, dummy_kv],
        layer_attn_out=[dummy_q, dummy_q],
        layer_mlp_mid=[dummy_mid, dummy_mid],
        logits=logits_ghost,
    )
    commit = build_layer_commitment(
        manifest_ref="m" * 64,
        request_digest="r" * 64,
        prompt_token_ids=prompt,
        generated_token_ids=g_ids,
        trace=ghost_trace,
    )
    ch = derive_layer_challenge(commit, cfg, num_row_probes=6)
    l_idx = ch.audited_layer
    p = f"model.layers.{l_idx}"
    h_in = ghost_trace.layer_states[l_idx]
    h_out = ghost_trace.layer_states[l_idx + 1]

    # Adversary solves an underdetermined lstsq system targeting Phase-1 `ch.down_rows`
    u_a = rms_norm(h_in, weights[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
    q = (u_a @ weights[f"{p}.self_attn.q_proj.weight"].T).astype(np.float32)
    k = (u_a @ weights[f"{p}.self_attn.k_proj.weight"].T).astype(np.float32)
    v = (u_a @ weights[f"{p}.self_attn.v_proj.weight"].T).astype(np.float32)
    ctx = causal_gqa_attention(q, k, v, cfg)
    ao = (ctx @ weights[f"{p}.self_attn.o_proj.weight"].T).astype(np.float32)
    h_mid = h_in + ao
    u_m = rms_norm(h_mid, weights[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
    forged_mid = np.zeros((s_len, cfg.intermediate_size), dtype=np.float32)
    for j in ch.gate_up_rows:
        forged_mid[:, j] = silu(u_m @ weights[f"{p}.mlp.gate_proj.weight"][j]) * (
            u_m @ weights[f"{p}.mlp.up_proj.weight"][j]
        )
    free_cols = [c for c in range(cfg.intermediate_size) if c not in set(ch.gate_up_rows)]
    w_dn_sub = weights[f"{p}.mlp.down_proj.weight"][list(ch.down_rows), :]
    rhs = (h_out[:, list(ch.down_rows)] - h_mid[:, list(ch.down_rows)]) - (forged_mid @ w_dn_sub.T)
    sol, *_ = np.linalg.lstsq(w_dn_sub[:, free_cols], rhs.T, rcond=None)
    forged_mid[:, free_cols] = sol.T.astype(np.float32)

    base_op = open_layer_audit(commit, ch, ghost_trace)
    forged_op = type(base_op)(
        **{
            **base_op.__dict__,
            "q": q,
            "k": k,
            "v": v,
            "attn_out": ao,
            "mlp_mid": forged_mid,
        }
    )
    verdict = verify_layer_audit(commit, ch, forged_op, cfg, store, require_greedy_dominance=False)
    assert not verdict.passed, "Phase-2 Fiat-Shamir must reject adaptive lstsq forgery!"
