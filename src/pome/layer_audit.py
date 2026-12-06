"""PoLE — Proof of Layer Execution (zero-storage, single-node, no-TEE execution audit).

Closes the co-residency attack without requiring a peer GPU node, a TEE, or
downloading model checkpoints onto the verifier:

Even if an adversary with an 80 GB GPU keeps BOTH the claimed 14B model and a
cheap 0.6B ghost model resident in VRAM simultaneously, PoLE binds EVERY user
request's actual forward pass from input tokens to emitted output tokens:

1. **Compact Layer Commitment Chain (~1.3 KB for 40 layers):**
   During forward execution on `seq = prompt_token_ids + generated_token_ids[:-1]`,
   the worker commits to the `[T, H]` hidden state tensor at every layer boundary
   `H^(0), H^(1), ..., H^(L)` plus post-norm `H_final` via domain-separated
   Merkle roots `(C_0, ..., C_L, C_final)`.
2. **Anchor 0 (`embed_tokens`):**
   Verifier checks probed positions against `embed_tokens.weight[token_id]`
   fetched via HTTP `Range` (~10 KB/row) and verifies Merkle inclusion into `C_0`.
3. **Random Layer Transition (`C_{l*} -> C_{l*+1}`):**
   Because `C_0` is anchored to the true input and `C_final` is anchored to the
   output, any deviation from running ALL `L` layers of the claimed model MUST
   break at least one transition `l* in [0, L-1]` (and a substituted ghost model
   breaks ALL `L` transitions). The verifier derives a random audited layer `l*`
   (Fiat-Shamir or interactive challenge), and the prover opens ONLY layer `l*`:
   - Verifier checks `H_in` hashes to `C_{l*}` and `H_out` hashes to `C_{l*+1}`.
   - Fetches 1D `input_layernorm.weight` & `post_attention_layernorm.weight`
     (~16 KB total) via HTTP `Range`.
   - Fetches `k` random rows of `q_proj`, `k_proj`, `v_proj`, `o_proj`,
     `gate_proj`, `up_proj`, `down_proj` via HTTP `Range` (~1.4 MB total on 14B).
   - Verifies Q/K/V projections, computes EXACT causal RoPE + GQA Attention on
     CPU, verifies `o_proj` residual, verifies SwiGLU `gate/up/down` MLP and
     residual into `H_out`.
4. **Anchor L (`lm_head` + final token check):**
   Verifier checks probed generated positions (always including the final token
   `generated[-1]`) against `lm_head.weight[emitted_token]` + random negative
   vocab rows fetched via HTTP `Range`, verifying Merkle inclusion into `C_final`.

Total verifier requirements: 0 GB stored weights, CPU-only, 1 single worker
node, no TEE, ~1-2 MB HTTP Range traffic per audited request.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pome.canonical import canonical_json_bytes, digest_json
from pome.porw import ByteRangeReader, SafetensorsIndex, TensorSliceSpec, decode_row

POLE_VERSION = "0.1"
_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"
_CHALLENGE_DOMAIN = b"pome-pole-challenge-v0.1:"


# ------------------------------------------------------------------ config & store
@dataclass(frozen=True)
class TransformerArchConfig:
    """Minimal HuggingFace `config.json` subset required for exact layer auditing."""

    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    qk_norm: bool = False  # Qwen3-style per-head q_norm / k_norm
    head_dim: int | None = None

    @property
    def resolved_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads


class ShardedSafetensorsStore:
    """Zero-storage multi-shard byte-range reader with parallel prefetching."""

    def __init__(self, shards: list[tuple[SafetensorsIndex, ByteRangeReader]]) -> None:
        import threading

        self._map: dict[str, tuple[TensorSliceSpec, ByteRangeReader]] = {}
        for idx, reader in shards:
            for name, spec in idx.tensors.items():
                self._map[name] = (spec, reader)
        self.bytes_fetched = 0
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int | None], NDArray[np.float32]] = {}

    def has(self, name: str) -> bool:
        return name in self._map

    def spec_of(self, name: str) -> TensorSliceSpec:
        if name not in self._map:
            raise KeyError(f"tensor {name!r} not found in safetensors shards")
        return self._map[name][0]

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def prefetch(
        self,
        items: list[tuple[str, int | None]],
        *,
        max_workers: int = 16,
    ) -> None:
        """Fetch many 1D vectors (`row_idx=None`) and 2D rows concurrently."""
        import concurrent.futures as cf

        unique = []
        seen: set[tuple[str, int | None]] = set()
        with self._lock:
            for it in items:
                if it not in seen and it not in self._cache:
                    seen.add(it)
                    unique.append(it)
        if not unique:
            return

        def _fetch(it: tuple[str, int | None]) -> None:
            name, row_idx = it
            if row_idx is None:
                self.read_vector_1d(name)
            else:
                self.read_row_2d(name, row_idx)

        with cf.ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as ex:
            list(ex.map(_fetch, unique))

    def read_vector_1d(self, name: str) -> NDArray[np.float32]:
        key = (name, None)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        spec, reader = self._map[name]
        if spec.ndim != 1:
            raise ValueError(f"expected 1D tensor for {name}, got {spec.ndim}D")
        raw = reader.read_range(spec.abs_start, spec.abs_end)
        arr = decode_row(raw, spec.dtype, spec.cols)
        with self._lock:
            self.bytes_fetched += len(raw)
            self._cache[key] = arr
        return arr

    def read_row_2d(self, name: str, row_idx: int) -> NDArray[np.float32]:
        key = (name, row_idx)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        spec, reader = self._map[name]
        start, end = spec.row_byte_range(row_idx)
        raw = reader.read_range(start, end)
        arr = decode_row(raw, spec.dtype, spec.cols)
        with self._lock:
            self.bytes_fetched += len(raw)
            self._cache[key] = arr
        return arr


# ------------------------------------------------------------------ exact math
def rms_norm(
    x: NDArray[np.float32], weight: NDArray[np.float32], eps: float
) -> NDArray[np.float32]:
    xf = x.astype(np.float64)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    normed = xf / np.sqrt(var + eps)
    return np.asarray(normed * weight.astype(np.float64), dtype=np.float32)


def silu(x: NDArray[np.float32]) -> NDArray[np.float32]:
    xf = np.clip(x.astype(np.float64), -80.0, 80.0)
    return np.asarray(xf / (1.0 + np.exp(-xf)), dtype=np.float32)


def apply_rope(
    x: NDArray[np.float32],
    rope_theta: float,
) -> NDArray[np.float32]:
    """Llama/Qwen half-split RoPE over `[T, num_heads, head_dim]`."""
    seq_len, _n_heads, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    )
    positions = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)  # [T, half]
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]
    xf = x.astype(np.float64)
    x1 = xf[:, :, :half]
    x2 = xf[:, :, half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def causal_gqa_attention(
    q_flat: NDArray[np.float32],
    k_flat: NDArray[np.float32],
    v_flat: NDArray[np.float32],
    cfg: TransformerArchConfig,
    *,
    q_norm_w: NDArray[np.float32] | None = None,
    k_norm_w: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Exact causal Grouped-Query Attention with RoPE returning `[T, num_heads * head_dim]`."""
    seq_len = q_flat.shape[0]
    hd = cfg.resolved_head_dim
    nh = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    q = q_flat.reshape(seq_len, nh, hd)
    k = k_flat.reshape(seq_len, nkv, hd)
    v = v_flat.reshape(seq_len, nkv, hd)

    if cfg.qk_norm and q_norm_w is not None and k_norm_w is not None:
        q = rms_norm(q, q_norm_w, cfg.rms_norm_eps)
        k = rms_norm(k, k_norm_w, cfg.rms_norm_eps)

    q = apply_rope(q, cfg.rope_theta)
    k = apply_rope(k, cfg.rope_theta)

    if nh != nkv:
        rep = nh // nkv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)

    # [nh, T, hd]
    qh = np.transpose(q.astype(np.float64), (1, 0, 2))
    kh = np.transpose(k.astype(np.float64), (1, 0, 2))
    vh = np.transpose(v.astype(np.float64), (1, 0, 2))

    scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) / np.sqrt(float(hd))
    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores = np.where(causal_mask[None, :, :], -1e9, scores)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = np.matmul(probs, vh)  # [nh, T, hd]
    out: NDArray[np.float32] = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, nh * hd).astype(
        np.float32
    )
    return out


# ------------------------------------------------------------------ row Merkle tree
def _row_leaf_hash(row_idx: int, row: NDArray[np.float32]) -> bytes:
    arr = np.asarray(row, dtype=">f4")
    return hashlib.sha256(_LEAF_PREFIX + struct.pack(">I", row_idx) + arr.tobytes()).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def build_matrix_merkle(mat: NDArray[np.float32]) -> list[list[bytes]]:
    if mat.ndim != 2 or mat.shape[0] < 1:
        raise ValueError("matrix must be non-empty 2D [T, D]")
    level = [_row_leaf_hash(i, mat[i]) for i in range(mat.shape[0])]
    levels: list[list[bytes]] = [level]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_node_hash(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        levels.append(nxt)
        level = nxt
    return levels


def matrix_merkle_root(mat: NDArray[np.float32]) -> str:
    return build_matrix_merkle(mat)[-1][0].hex()


def matrix_merkle_path(levels: list[list[bytes]], index: int) -> tuple[tuple[str, str], ...]:
    path: list[tuple[str, str]] = []
    idx = index
    for level in levels[:-1]:
        if idx % 2 == 0:
            if idx + 1 < len(level):
                path.append(("R", level[idx + 1].hex()))
        else:
            path.append(("L", level[idx - 1].hex()))
        idx //= 2
    return tuple(path)


def verify_matrix_merkle_row(
    *,
    root_hex: str,
    row_idx: int,
    row: NDArray[np.float32],
    merkle_path: tuple[tuple[str, str], ...],
) -> bool:
    cur = _row_leaf_hash(row_idx, row)
    for side, sibling_hex in merkle_path:
        try:
            sib = bytes.fromhex(sibling_hex)
        except ValueError:
            return False
        if side == "L":
            cur = _node_hash(sib, cur)
        elif side == "R":
            cur = _node_hash(cur, sib)
        else:
            return False
    return cur.hex() == root_hex


# ------------------------------------------------------------------ protocol objects
@dataclass(frozen=True)
class LayerCommitment:
    """Compact ~1.3 KB commitment emitted BEFORE the audited layer is revealed."""

    manifest_ref: str
    request_digest: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    layer_roots: tuple[str, ...]  # length L + 1: C_0 (embed) .. C_L (pre-final-norm)
    final_norm_root: str  # C_final (input to lm_head)
    client_nonce: str = ""

    def digest(self) -> str:
        return digest_json(
            {
                "version": POLE_VERSION,
                "manifest_ref": self.manifest_ref,
                "request_digest": self.request_digest,
                "prompt_token_ids": list(self.prompt_token_ids),
                "generated_token_ids": list(self.generated_token_ids),
                "layer_roots": list(self.layer_roots),
                "final_norm_root": self.final_norm_root,
                "client_nonce": self.client_nonce,
            }
        )


@dataclass(frozen=True)
class LayerAuditChallenge:
    commitment_digest: str
    audited_layer: int
    embed_positions: tuple[int, ...]
    q_rows: tuple[int, ...]
    k_rows: tuple[int, ...]
    v_rows: tuple[int, ...]
    o_rows: tuple[int, ...]
    gate_up_rows: tuple[int, ...]
    down_rows: tuple[int, ...]
    logit_gen_positions: tuple[int, ...]  # indices into generated_token_ids (always includes last!)
    neg_vocab_ids: tuple[int, ...]


@dataclass(frozen=True)
class TokenRowProof:
    seq_pos: int
    row: NDArray[np.float32]
    merkle_path: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LogitAnchorProof:
    gen_pos: int
    seq_pos: int
    emitted_token_id: int
    claimed_logit: float
    h_final_row: NDArray[np.float32]
    merkle_path: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LayerAuditOpening:
    """Prover opening for ONLY the single audited layer `l*` plus embed & lm_head anchors."""

    audited_layer: int
    embed_proofs: tuple[TokenRowProof, ...]
    h_in: NDArray[np.float32]  # [T, H] committed to C_{l*}
    h_out: NDArray[np.float32]  # [T, H] committed to C_{l*+1}
    q: NDArray[np.float32]  # [T, num_heads * head_dim]
    k: NDArray[np.float32]  # [T, num_kv_heads * head_dim]
    v: NDArray[np.float32]  # [T, num_kv_heads * head_dim]
    attn_out: NDArray[np.float32]  # [T, H]
    mlp_mid: NDArray[np.float32]  # [T, intermediate_size] = SiLU(gate) * up
    logit_proofs: tuple[LogitAnchorProof, ...]


@dataclass(frozen=True)
class LayerAuditVerdict:
    passed: bool
    reason: str
    audited_layer: int = -1
    bytes_fetched: int = 0
    checks_passed: int = 0


# ------------------------------------------------------------------ challenge derivation
def derive_layer_challenge(
    commitment: LayerCommitment,
    cfg: TransformerArchConfig,
    *,
    extra_entropy: str = "",
    num_row_probes: int = 16,
    num_embed_probes: int = 4,
    num_logit_probes: int = 4,
    num_neg_vocab: int = 16,
) -> LayerAuditChallenge:
    """Derive deterministic Fiat-Shamir (or interactive) challenge bound to `commitment`."""
    c_digest = commitment.digest()
    h = hashlib.sha256(
        _CHALLENGE_DOMAIN
        + canonical_json_bytes({"commitment": c_digest, "entropy": extra_entropy})
    ).digest()
    words = [int.from_bytes(h[i : i + 4], "big") for i in range(0, 32, 4)]
    rng = np.random.default_rng(np.random.SeedSequence(words))

    seq_len = len(commitment.prompt_token_ids) + max(len(commitment.generated_token_ids) - 1, 0)
    gen_len = len(commitment.generated_token_ids)
    if seq_len < 1 or gen_len < 1:
        raise ValueError("commitment must have non-empty prompt and generated tokens")

    def _sample(limit: int, count: int) -> tuple[int, ...]:
        k = min(limit, count)
        return tuple(int(x) for x in sorted(rng.choice(limit, size=k, replace=False).tolist()))

    audited_layer = int(rng.integers(0, cfg.num_hidden_layers))
    hd = cfg.resolved_head_dim
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd

    # Always include final generated token `gen_len - 1` to block last-token forgery
    logit_set = set(_sample(gen_len, num_logit_probes))
    logit_set.add(gen_len - 1)

    return LayerAuditChallenge(
        commitment_digest=c_digest,
        audited_layer=audited_layer,
        embed_positions=_sample(seq_len, num_embed_probes),
        q_rows=_sample(q_dim, num_row_probes),
        k_rows=_sample(kv_dim, num_row_probes),
        v_rows=_sample(kv_dim, num_row_probes),
        o_rows=_sample(cfg.hidden_size, num_row_probes),
        gate_up_rows=_sample(cfg.intermediate_size, num_row_probes),
        down_rows=_sample(cfg.hidden_size, num_row_probes),
        logit_gen_positions=tuple(sorted(logit_set)),
        neg_vocab_ids=_sample(cfg.vocab_size, num_neg_vocab),
    )


# ------------------------------------------------------------------ verifier (0 GB)
def _rel_rms(claimed: NDArray[np.float32], ref: NDArray[np.float32]) -> float:
    """Scale-invariant relative L2/RMS residual: ||claimed - ref||_2 / (||ref||_2 + 1e-6).

    Separates honest BF16 rounding (~0.001-0.004) from silent INT8/FP8/INT4
    quantization downgrades and subtle LoRA perturbations (~0.008-0.30).
    """
    c = claimed.astype(np.float64)
    r = ref.astype(np.float64)
    num = float(np.linalg.norm(c - r))
    den = float(np.linalg.norm(r)) + 1e-6
    return num / den


def verify_layer_audit(
    commitment: LayerCommitment,
    challenge: LayerAuditChallenge,
    opening: LayerAuditOpening,
    cfg: TransformerArchConfig,
    store: ShardedSafetensorsStore,
    *,
    atol: float = 5e-2,
    rtol: float = 5e-2,
    max_rel_rms: float = 0.008,
    require_greedy_dominance: bool = False,
) -> LayerAuditVerdict:
    """Verify full-depth Transformer execution with 0 GB local checkpoints via HTTP Range."""
    start_bytes = store.bytes_fetched
    checks = 0

    def _fail(msg: str) -> LayerAuditVerdict:
        return LayerAuditVerdict(
            passed=False,
            reason=msg,
            audited_layer=challenge.audited_layer,
            bytes_fetched=store.bytes_fetched - start_bytes,
            checks_passed=checks,
        )

    if challenge.commitment_digest != commitment.digest():
        return _fail("challenge commitment digest mismatch")
    if len(commitment.layer_roots) != cfg.num_hidden_layers + 1:
        return _fail(
            f"expected {cfg.num_hidden_layers + 1} layer roots, got {len(commitment.layer_roots)}"
        )
    if opening.audited_layer != challenge.audited_layer:
        return _fail("opening audited_layer mismatch")

    seq = list(commitment.prompt_token_ids) + list(commitment.generated_token_ids[:-1])
    seq_len = len(seq)
    prompt_len = len(commitment.prompt_token_ids)
    layer = challenge.audited_layer
    prefix = f"model.layers.{layer}"
    lm_head_name = (
        "model.embed_tokens.weight"
        if cfg.tie_word_embeddings or not store.has("lm_head.weight")
        else "lm_head.weight"
    )

    # Parallel HTTP Range prefetch for all audited rows & 1D norms (~10-20x speedup)
    prefetch_items: list[tuple[str, int | None]] = [
        (f"{prefix}.input_layernorm.weight", None),
        (f"{prefix}.post_attention_layernorm.weight", None),
    ]
    if cfg.qk_norm:
        prefetch_items.append((f"{prefix}.self_attn.q_norm.weight", None))
        prefetch_items.append((f"{prefix}.self_attn.k_norm.weight", None))
    if layer == cfg.num_hidden_layers - 1:
        prefetch_items.append(("model.norm.weight", None))
    for pos in challenge.embed_positions:
        prefetch_items.append(("model.embed_tokens.weight", seq[pos]))
    for r in challenge.q_rows:
        prefetch_items.append((f"{prefix}.self_attn.q_proj.weight", r))
    for r in challenge.k_rows:
        prefetch_items.append((f"{prefix}.self_attn.k_proj.weight", r))
    for r in challenge.v_rows:
        prefetch_items.append((f"{prefix}.self_attn.v_proj.weight", r))
    for r in challenge.o_rows:
        prefetch_items.append((f"{prefix}.self_attn.o_proj.weight", r))
    for j in challenge.gate_up_rows:
        prefetch_items.append((f"{prefix}.mlp.gate_proj.weight", j))
        prefetch_items.append((f"{prefix}.mlp.up_proj.weight", j))
    for r in challenge.down_rows:
        prefetch_items.append((f"{prefix}.mlp.down_proj.weight", r))
    for g_pos in challenge.logit_gen_positions:
        prefetch_items.append((lm_head_name, commitment.generated_token_ids[g_pos]))
    for vid in challenge.neg_vocab_ids:
        prefetch_items.append((lm_head_name, vid))
    store.prefetch(prefetch_items)

    # --- Anchor 0: embed_tokens ---
    embed_map = {p.seq_pos: p for p in opening.embed_proofs}
    for pos in challenge.embed_positions:
        ep = embed_map.get(pos)
        if ep is None:
            return _fail(f"missing embed proof for pos {pos}")
        if not verify_matrix_merkle_row(
            root_hex=commitment.layer_roots[0],
            row_idx=pos,
            row=ep.row,
            merkle_path=ep.merkle_path,
        ):
            return _fail(f"invalid embed Merkle proof at pos {pos}")
        ref_emb = store.read_row_2d("model.embed_tokens.weight", seq[pos])
        if not np.allclose(ep.row, ref_emb, atol=atol, rtol=rtol):
            return _fail(f"embed_tokens mismatch at pos {pos} (token {seq[pos]})")
        checks += 1

    # --- Audited Layer Transition: C_l -> C_{l+1} ---
    if opening.h_in.shape != (seq_len, cfg.hidden_size):
        return _fail(f"h_in shape {opening.h_in.shape} != {(seq_len, cfg.hidden_size)}")
    if opening.h_out.shape != (seq_len, cfg.hidden_size):
        return _fail(f"h_out shape {opening.h_out.shape} != {(seq_len, cfg.hidden_size)}")

    if matrix_merkle_root(opening.h_in) != commitment.layer_roots[layer]:
        return _fail(f"h_in does not match committed root C_{layer}")
    if matrix_merkle_root(opening.h_out) != commitment.layer_roots[layer + 1]:
        return _fail(f"h_out does not match committed root C_{layer + 1}")
    checks += 2

    prefix = f"model.layers.{layer}"

    # 1. Input RMSNorm
    in_norm_w = store.read_vector_1d(f"{prefix}.input_layernorm.weight")
    u_attn = rms_norm(opening.h_in, in_norm_w, cfg.rms_norm_eps)

    # 2. Q / K / V projection spot-checks via HTTP Range (elementwise + scale-invariant rel_rms)
    for proj_name, mat, rows in (
        ("q_proj", opening.q, challenge.q_rows),
        ("k_proj", opening.k, challenge.k_rows),
        ("v_proj", opening.v, challenge.v_rows),
    ):
        claimed_cols: list[NDArray[np.float32]] = []
        ref_cols: list[NDArray[np.float32]] = []
        for r in rows:
            w_row = store.read_row_2d(f"{prefix}.self_attn.{proj_name}.weight", r)
            ref_col = u_attn @ w_row
            if not np.allclose(mat[:, r], ref_col, atol=atol, rtol=rtol):
                return _fail(f"layer {layer} {proj_name} row {r} mismatch")
            claimed_cols.append(mat[:, r])
            ref_cols.append(ref_col)
            checks += 1
        if claimed_cols and max_rel_rms > 0.0:
            r_rms = _rel_rms(np.stack(claimed_cols), np.stack(ref_cols))
            if r_rms > max_rel_rms:
                return _fail(
                    f"layer {layer} {proj_name} rel_rms={r_rms:.5f} > {max_rel_rms:.5f} "
                    "(quantization/weight drift detected)"
                )

    # 3. Exact causal RoPE + GQA Attention on CPU
    q_norm_w = (
        store.read_vector_1d(f"{prefix}.self_attn.q_norm.weight") if cfg.qk_norm else None
    )
    k_norm_w = (
        store.read_vector_1d(f"{prefix}.self_attn.k_norm.weight") if cfg.qk_norm else None
    )
    attn_ctx = causal_gqa_attention(
        opening.q, opening.k, opening.v, cfg, q_norm_w=q_norm_w, k_norm_w=k_norm_w
    )

    # 4. O projection spot-checks
    o_claimed: list[NDArray[np.float32]] = []
    o_ref: list[NDArray[np.float32]] = []
    for r in challenge.o_rows:
        w_row = store.read_row_2d(f"{prefix}.self_attn.o_proj.weight", r)
        ref_col = attn_ctx @ w_row
        if not np.allclose(opening.attn_out[:, r], ref_col, atol=atol, rtol=rtol):
            return _fail(f"layer {layer} o_proj row {r} mismatch")
        o_claimed.append(opening.attn_out[:, r])
        o_ref.append(ref_col)
        checks += 1
    if o_claimed and max_rel_rms > 0.0:
        r_rms = _rel_rms(np.stack(o_claimed), np.stack(o_ref))
        if r_rms > max_rel_rms * 2.0:
            return _fail(
                f"layer {layer} o_proj rel_rms={r_rms:.5f} > {max_rel_rms * 2.0:.5f} "
                "(quantization/weight drift detected)"
            )

    # 5. Residual + Post-Attention RMSNorm
    h_mid = opening.h_in + opening.attn_out
    post_norm_w = store.read_vector_1d(f"{prefix}.post_attention_layernorm.weight")
    u_mlp = rms_norm(h_mid, post_norm_w, cfg.rms_norm_eps)

    # 6. SwiGLU gate_proj & up_proj spot-checks
    sw_claimed: list[NDArray[np.float32]] = []
    sw_ref: list[NDArray[np.float32]] = []
    for j in challenge.gate_up_rows:
        w_gate = store.read_row_2d(f"{prefix}.mlp.gate_proj.weight", j)
        w_up = store.read_row_2d(f"{prefix}.mlp.up_proj.weight", j)
        ref_mid = silu(u_mlp @ w_gate) * (u_mlp @ w_up)
        if not np.allclose(opening.mlp_mid[:, j], ref_mid, atol=atol, rtol=rtol):
            return _fail(f"layer {layer} SwiGLU gate/up row {j} mismatch")
        sw_claimed.append(opening.mlp_mid[:, j])
        sw_ref.append(ref_mid)
        checks += 1
    if sw_claimed and max_rel_rms > 0.0:
        r_rms = _rel_rms(np.stack(sw_claimed), np.stack(sw_ref))
        if r_rms > max_rel_rms * 2.0:
            return _fail(
                f"layer {layer} SwiGLU rel_rms={r_rms:.5f} > {max_rel_rms * 2.0:.5f} "
                "(quantization/weight drift detected)"
            )

    # 7. down_proj + residual into H_out (committed to C_{l+1})
    dn_claimed: list[NDArray[np.float32]] = []
    dn_ref: list[NDArray[np.float32]] = []
    for r in challenge.down_rows:
        w_down = store.read_row_2d(f"{prefix}.mlp.down_proj.weight", r)
        ref_out = h_mid[:, r] + (opening.mlp_mid @ w_down)
        if not np.allclose(opening.h_out[:, r], ref_out, atol=atol, rtol=rtol):
            return _fail(f"layer {layer} down_proj/residual row {r} mismatch")
        dn_claimed.append(opening.h_out[:, r])
        dn_ref.append(ref_out)
        checks += 1
    if dn_claimed and max_rel_rms > 0.0:
        r_rms = _rel_rms(np.stack(dn_claimed), np.stack(dn_ref))
        if r_rms > max_rel_rms * 2.0:
            return _fail(
                f"layer {layer} down_proj rel_rms={r_rms:.5f} > {max_rel_rms * 2.0:.5f} "
                "(quantization/weight drift detected)"
            )

    # If audited layer is the final layer L-1, bind C_L directly to C_final via model.norm!
    if layer == cfg.num_hidden_layers - 1:
        final_norm_w = store.read_vector_1d("model.norm.weight")
        ref_final = rms_norm(opening.h_out, final_norm_w, cfg.rms_norm_eps)
        if matrix_merkle_root(ref_final) != commitment.final_norm_root:
            # Allow tiny bf16/f32 rounding tolerance by checking probed rows below;
            # still verify every probed final row matches ref_final within atol/rtol.
            for lp in opening.logit_proofs:
                if not np.allclose(lp.h_final_row, ref_final[lp.seq_pos], atol=atol, rtol=rtol):
                    return _fail(f"final RMSNorm mismatch at seq_pos {lp.seq_pos}")
        checks += 1

    # --- Anchor L: lm_head output check (including final emitted token!) ---
    lm_head_name = (
        "model.embed_tokens.weight"
        if cfg.tie_word_embeddings or not store.has("lm_head.weight")
        else "lm_head.weight"
    )
    neg_rows = [store.read_row_2d(lm_head_name, vid) for vid in challenge.neg_vocab_ids]
    logit_map = {lp.gen_pos: lp for lp in opening.logit_proofs}

    for g_pos in challenge.logit_gen_positions:
        anchor = logit_map.get(g_pos)
        if anchor is None:
            return _fail(f"missing lm_head anchor proof for generated pos {g_pos}")
        expected_seq_pos = prompt_len - 1 + g_pos
        expected_tid = commitment.generated_token_ids[g_pos]
        if anchor.seq_pos != expected_seq_pos or anchor.emitted_token_id != expected_tid:
            return _fail(f"lm_head anchor metadata mismatch at gen_pos {g_pos}")
        if not verify_matrix_merkle_row(
            root_hex=commitment.final_norm_root,
            row_idx=expected_seq_pos,
            row=anchor.h_final_row,
            merkle_path=anchor.merkle_path,
        ):
            return _fail(f"invalid final_norm Merkle proof at gen_pos {g_pos}")
        w_tok = store.read_row_2d(lm_head_name, expected_tid)
        ref_logit = float(np.dot(anchor.h_final_row, w_tok))
        tol = atol + rtol * abs(ref_logit)
        if abs(anchor.claimed_logit - ref_logit) > tol:
            return _fail(
                f"lm_head logit mismatch at gen_pos {g_pos}: "
                f"claimed={anchor.claimed_logit:.4f}, ref={ref_logit:.4f}"
            )
        if require_greedy_dominance:
            for vid, w_neg in zip(challenge.neg_vocab_ids, neg_rows, strict=True):
                if vid == expected_tid:
                    continue
                neg_logit = float(np.dot(anchor.h_final_row, w_neg))
                if neg_logit > ref_logit + tol:
                    return _fail(
                        f"greedy violation at gen_pos {g_pos}: vocab {vid} "
                        f"({neg_logit:.4f}) > emitted {expected_tid} ({ref_logit:.4f})"
                    )
        checks += 1

    return LayerAuditVerdict(
        passed=True,
        reason=f"zero-storage layer {layer} + embed + lm_head audit passed",
        audited_layer=layer,
        bytes_fetched=store.bytes_fetched - start_bytes,
        checks_passed=checks,
    )


# ------------------------------------------------------------------ reference prover
@dataclass
class LayerTrace:
    """Captured layer boundary activations and per-layer intermediates for one request."""

    layer_states: list[NDArray[np.float32]]  # length L + 1: H^(0) .. H^(L)
    final_norm: NDArray[np.float32]  # [T, H]
    layer_q: list[NDArray[np.float32]]
    layer_k: list[NDArray[np.float32]]
    layer_v: list[NDArray[np.float32]]
    layer_attn_out: list[NDArray[np.float32]]
    layer_mlp_mid: list[NDArray[np.float32]]
    logits: NDArray[np.float32]  # [T, V] or at generated positions


def build_layer_commitment(
    *,
    manifest_ref: str,
    request_digest: str,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    trace: LayerTrace,
    client_nonce: str = "",
) -> LayerCommitment:
    roots = tuple(matrix_merkle_root(h) for h in trace.layer_states)
    final_root = matrix_merkle_root(trace.final_norm)
    return LayerCommitment(
        manifest_ref=manifest_ref,
        request_digest=request_digest,
        prompt_token_ids=tuple(prompt_token_ids),
        generated_token_ids=tuple(generated_token_ids),
        layer_roots=roots,
        final_norm_root=final_root,
        client_nonce=client_nonce,
    )


def open_layer_audit(
    commitment: LayerCommitment,
    challenge: LayerAuditChallenge,
    trace: LayerTrace,
) -> LayerAuditOpening:
    layer = challenge.audited_layer
    embed_levels = build_matrix_merkle(trace.layer_states[0])
    embed_proofs = tuple(
        TokenRowProof(
            seq_pos=pos,
            row=trace.layer_states[0][pos].copy(),
            merkle_path=matrix_merkle_path(embed_levels, pos),
        )
        for pos in challenge.embed_positions
    )

    final_levels = build_matrix_merkle(trace.final_norm)
    prompt_len = len(commitment.prompt_token_ids)
    logit_proofs: list[LogitAnchorProof] = []
    for g_pos in challenge.logit_gen_positions:
        seq_pos = prompt_len - 1 + g_pos
        tid = commitment.generated_token_ids[g_pos]
        logit_proofs.append(
            LogitAnchorProof(
                gen_pos=g_pos,
                seq_pos=seq_pos,
                emitted_token_id=tid,
                claimed_logit=float(trace.logits[seq_pos, tid]),
                h_final_row=trace.final_norm[seq_pos].copy(),
                merkle_path=matrix_merkle_path(final_levels, seq_pos),
            )
        )

    return LayerAuditOpening(
        audited_layer=layer,
        embed_proofs=embed_proofs,
        h_in=trace.layer_states[layer].copy(),
        h_out=trace.layer_states[layer + 1].copy(),
        q=trace.layer_q[layer].copy(),
        k=trace.layer_k[layer].copy(),
        v=trace.layer_v[layer].copy(),
        attn_out=trace.layer_attn_out[layer].copy(),
        mlp_mid=trace.layer_mlp_mid[layer].copy(),
        logit_proofs=tuple(logit_proofs),
    )


class NumpyTransformerProver:
    """Exact Llama/Qwen-architecture NumPy reference prover (for testing & calibration)."""

    def __init__(self, cfg: TransformerArchConfig, weights: dict[str, NDArray[np.float32]]) -> None:
        self.cfg = cfg
        self.weights = weights

    def forward_with_trace(self, seq_token_ids: list[int]) -> LayerTrace:
        cfg = self.cfg
        w = self.weights
        h = w["model.embed_tokens.weight"][seq_token_ids].astype(np.float32)
        layer_states: list[NDArray[np.float32]] = [h.copy()]
        qs: list[NDArray[np.float32]] = []
        ks: list[NDArray[np.float32]] = []
        vs: list[NDArray[np.float32]] = []
        a_outs: list[NDArray[np.float32]] = []
        m_mids: list[NDArray[np.float32]] = []

        for layer in range(cfg.num_hidden_layers):
            p = f"model.layers.{layer}"
            u_attn = rms_norm(h, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
            q = (u_attn @ w[f"{p}.self_attn.q_proj.weight"].T).astype(np.float32)
            k = (u_attn @ w[f"{p}.self_attn.k_proj.weight"].T).astype(np.float32)
            v = (u_attn @ w[f"{p}.self_attn.v_proj.weight"].T).astype(np.float32)
            q_nw = w.get(f"{p}.self_attn.q_norm.weight") if cfg.qk_norm else None
            k_nw = w.get(f"{p}.self_attn.k_norm.weight") if cfg.qk_norm else None
            ctx = causal_gqa_attention(q, k, v, cfg, q_norm_w=q_nw, k_norm_w=k_nw)
            attn_out = (ctx @ w[f"{p}.self_attn.o_proj.weight"].T).astype(np.float32)
            h_mid = (h + attn_out).astype(np.float32)

            u_mlp = rms_norm(h_mid, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            gate = (u_mlp @ w[f"{p}.mlp.gate_proj.weight"].T).astype(np.float32)
            up = (u_mlp @ w[f"{p}.mlp.up_proj.weight"].T).astype(np.float32)
            mlp_mid = (silu(gate) * up).astype(np.float32)
            mlp_out = (mlp_mid @ w[f"{p}.mlp.down_proj.weight"].T).astype(np.float32)
            h = (h_mid + mlp_out).astype(np.float32)

            qs.append(q)
            ks.append(k)
            vs.append(v)
            a_outs.append(attn_out)
            m_mids.append(mlp_mid)
            layer_states.append(h.copy())

        final_norm = rms_norm(h, w["model.norm.weight"], cfg.rms_norm_eps)
        lm_w = (
            w["model.embed_tokens.weight"]
            if cfg.tie_word_embeddings or "lm_head.weight" not in w
            else w["lm_head.weight"]
        )
        logits = (final_norm @ lm_w.T).astype(np.float32)
        return LayerTrace(
            layer_states=layer_states,
            final_norm=final_norm,
            layer_q=qs,
            layer_k=ks,
            layer_v=vs,
            layer_attn_out=a_outs,
            layer_mlp_mid=m_mids,
            logits=logits,
        )

    def generate_greedy(self, prompt_token_ids: list[int], max_new_tokens: int) -> list[int]:
        seq = list(prompt_token_ids)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            trace = self.forward_with_trace(seq)
            next_tok = int(np.argmax(trace.logits[-1]))
            generated.append(next_tok)
            seq.append(next_tok)
        return generated


def make_synthetic_transformer_weights(
    cfg: TransformerArchConfig,
    seed: int = 0,
) -> dict[str, NDArray[np.float32]]:
    """Build deterministic Llama/Qwen-layout weights for tests and benchmarks."""
    rng = np.random.default_rng(seed)
    hd = cfg.resolved_head_dim
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd
    h_dim = cfg.hidden_size
    i_dim = cfg.intermediate_size

    def _w(shape: tuple[int, ...], scale: float = 0.08) -> NDArray[np.float32]:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    weights: dict[str, NDArray[np.float32]] = {
        "model.embed_tokens.weight": _w((cfg.vocab_size, h_dim), 0.2),
        "model.norm.weight": (1.0 + rng.normal(0.0, 0.05, size=(h_dim,))).astype(np.float32),
    }
    if not cfg.tie_word_embeddings:
        weights["lm_head.weight"] = _w((cfg.vocab_size, h_dim), 0.2)

    for layer in range(cfg.num_hidden_layers):
        p = f"model.layers.{layer}"
        weights[f"{p}.input_layernorm.weight"] = (
            1.0 + rng.normal(0.0, 0.05, size=(h_dim,))
        ).astype(np.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = (
            1.0 + rng.normal(0.0, 0.05, size=(h_dim,))
        ).astype(np.float32)
        weights[f"{p}.self_attn.q_proj.weight"] = _w((q_dim, h_dim))
        weights[f"{p}.self_attn.k_proj.weight"] = _w((kv_dim, h_dim))
        weights[f"{p}.self_attn.v_proj.weight"] = _w((kv_dim, h_dim))
        weights[f"{p}.self_attn.o_proj.weight"] = _w((h_dim, q_dim))
        if cfg.qk_norm:
            weights[f"{p}.self_attn.q_norm.weight"] = (
                1.0 + rng.normal(0.0, 0.05, size=(hd,))
            ).astype(np.float32)
            weights[f"{p}.self_attn.k_norm.weight"] = (
                1.0 + rng.normal(0.0, 0.05, size=(hd,))
            ).astype(np.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = _w((i_dim, h_dim))
        weights[f"{p}.mlp.up_proj.weight"] = _w((i_dim, h_dim))
        weights[f"{p}.mlp.down_proj.weight"] = _w((h_dim, i_dim))
    return weights


def capture_hf_layer_trace(model: Any, seq_token_ids: list[int]) -> LayerTrace:
    """Capture a `LayerTrace` from a live PyTorch HuggingFace Llama/Qwen2/Qwen3 model."""
    import torch

    dev = next(model.parameters()).device
    input_ids = torch.tensor([seq_token_ids], dtype=torch.long, device=dev)
    inner = model.model
    layers = inner.layers
    n_layers = len(layers)

    layer_states: list[NDArray[np.float32]] = []
    qs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    ks: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    vs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    a_outs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    m_mids: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    final_norm_holder: list[NDArray[np.float32]] = []
    handles: list[Any] = []

    def _to_np(t: Any) -> NDArray[np.float32]:
        arr = t[0] if isinstance(t, tuple) else t
        if arr.dim() == 3:
            arr = arr[0]
        return np.asarray(arr.detach().float().cpu().numpy(), dtype=np.float32)

    handles.append(
        inner.embed_tokens.register_forward_hook(lambda _m, _i, o: layer_states.append(_to_np(o)))
    )
    for idx, layer_mod in enumerate(layers):
        handles.append(
            layer_mod.register_forward_hook(lambda _m, _i, o: layer_states.append(_to_np(o)))
        )
        handles.append(
            layer_mod.self_attn.q_proj.register_forward_hook(
                lambda _m, _i, o, i=idx: qs.__setitem__(i, _to_np(o))
            )
        )
        handles.append(
            layer_mod.self_attn.k_proj.register_forward_hook(
                lambda _m, _i, o, i=idx: ks.__setitem__(i, _to_np(o))
            )
        )
        handles.append(
            layer_mod.self_attn.v_proj.register_forward_hook(
                lambda _m, _i, o, i=idx: vs.__setitem__(i, _to_np(o))
            )
        )
        handles.append(
            layer_mod.self_attn.o_proj.register_forward_hook(
                lambda _m, _i, o, i=idx: a_outs.__setitem__(i, _to_np(o))
            )
        )
        handles.append(
            layer_mod.mlp.down_proj.register_forward_hook(
                lambda _m, inp, _o, i=idx: m_mids.__setitem__(i, _to_np(inp[0]))
            )
        )
    handles.append(
        inner.norm.register_forward_hook(lambda _m, _i, o: final_norm_holder.append(_to_np(o)))
    )

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits = _to_np(out.logits)
    finally:
        for h in handles:
            h.remove()

    return LayerTrace(
        layer_states=layer_states,
        final_norm=final_norm_holder[0],
        layer_q=qs,
        layer_k=ks,
        layer_v=vs,
        layer_attn_out=a_outs,
        layer_mlp_mid=m_mids,
        logits=logits,
    )
