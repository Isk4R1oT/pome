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
from pome.porw import (
    ByteRangeReader,
    HttpRangeReader,
    SafetensorsIndex,
    TensorSliceSpec,
    decode_row,
)

POLE_VERSION = "0.1"
_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"
_CHALLENGE_DOMAIN = b"pome-pole-challenge-v0.1:"


# ------------------------------------------------------------------ config & store
@dataclass(frozen=True)
class TransformerArchConfig:
    """Minimal HuggingFace `config.json` subset required for exact layer auditing.

    Supports dense GQA (Llama, Qwen2/3, Mistral), fused-QKV/GateUp (Phi-3/Phi-4),
    Post-RMSNorm + full-row QK-norm (OLMo-2), and routed Sparse MoE (Qwen3-MoE, Mixtral).
    """

    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    qk_norm: bool = False  # Per-head (Qwen3) or full-projection (OLMo-2) q_norm / k_norm
    head_dim: int | None = None
    post_norm: bool = False  # OLMo-2 post-attention / post-feedforward RMSNorm layout
    num_experts: int = 0  # >0 enables Sparse MoE auditing (PoLE-MoE)
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True

    @property
    def resolved_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0 and self.num_experts_per_tok > 0

    @property
    def resolved_moe_intermediate_size(self) -> int:
        return (
            self.moe_intermediate_size if self.moe_intermediate_size > 0 else self.intermediate_size
        )

    @classmethod
    def from_hf_dict(cls, d: dict[str, Any]) -> TransformerArchConfig:
        archs = d.get("architectures") or []
        arch0 = str(archs[0]) if archs else ""
        n_exp = int(d.get("num_experts") or d.get("num_local_experts") or 0)
        n_top = int(d.get("num_experts_per_tok") or 0)
        qk = bool(
            "Qwen3" in arch0
            or "Olmo2" in arch0
            or d.get("qk_layernorm", False)
            or d.get("use_qk_norm", False)
        )
        rope_theta = float(d.get("rope_theta") or 10000.0)
        rope_params = d.get("rope_parameters")
        if isinstance(rope_params, dict) and "rope_theta" in rope_params:
            rope_theta = float(rope_params["rope_theta"])
        return cls(
            num_hidden_layers=int(d["num_hidden_layers"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(
                d.get("intermediate_size") or d.get("moe_intermediate_size") or 0
            ),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d.get("num_key_value_heads", d["num_attention_heads"])),
            vocab_size=int(d["vocab_size"]),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            qk_norm=qk,
            head_dim=int(d["head_dim"]) if d.get("head_dim") is not None else None,
            post_norm=("Olmo2" in arch0),
            num_experts=n_exp,
            num_experts_per_tok=n_top,
            moe_intermediate_size=int(
                d.get("moe_intermediate_size") or d.get("intermediate_size") or 0
            ),
            norm_topk_prob=bool(d.get("norm_topk_prob", True)),
        )


class ShardedSafetensorsStore:
    """Zero-storage multi-shard byte-range reader with parallel prefetching."""

    def __init__(self, shards: list[tuple[SafetensorsIndex, ByteRangeReader]]) -> None:
        import threading

        self._map: dict[str, tuple[TensorSliceSpec, ByteRangeReader]] = {}
        for idx, reader in shards:
            for name, spec in idx.tensors.items():
                self._map[name] = (spec, reader)
        self.bytes_fetched = 0
        self.header_bytes_fetched = sum(getattr(r, "bytes_read", 0) for _, r in shards)
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int | None], NDArray[np.float32]] = {}
        self._mat_cache: dict[str, NDArray[np.float32]] = {}

    @classmethod
    def from_hf_repo(
        cls,
        repo_id: str,
        *,
        revision: str = "main",
        headers: dict[str, str] | None = None,
        max_workers: int = 16,
    ) -> ShardedSafetensorsStore:
        """Index a single- or multi-shard HuggingFace repo via HTTP Range (~10-160 KB total)."""
        import concurrent.futures as cf
        import json
        import urllib.error
        import urllib.request

        base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
        req_headers = dict(headers or {})
        shard_files: list[str]
        try:
            req = urllib.request.Request(
                f"{base}/model.safetensors.index.json", headers=req_headers
            )
            with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
                idx_json = json.loads(resp.read().decode("utf-8"))
            shard_files = sorted(set(idx_json["weight_map"].values()))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                shard_files = ["model.safetensors"]
            else:
                raise

        def _open_shard(fname: str) -> tuple[SafetensorsIndex, ByteRangeReader]:
            rdr = HttpRangeReader(f"{base}/{fname}", headers=req_headers)
            return SafetensorsIndex.from_reader(rdr), rdr

        with cf.ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(shard_files)))) as ex:
            shards = list(ex.map(_open_shard, shard_files))
        return cls(shards)

    def has(self, name: str) -> bool:
        return name in self._map

    def spec_of(self, name: str) -> TensorSliceSpec:
        if name not in self._map:
            raise KeyError(f"tensor {name!r} not found in safetensors shards")
        return self._map[name][0]

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._mat_cache.clear()

    def read_matrix_2d(self, name: str) -> NDArray[np.float32]:
        """Fetch an entire compact 2D matrix (e.g., MoE router `mlp.gate`) in one Range read."""
        with self._lock:
            cached = self._mat_cache.get(name)
        if cached is not None:
            return cached
        spec, reader = self._map[name]
        if spec.ndim != 2:
            raise ValueError(f"expected 2D tensor for {name}, got {spec.ndim}D")
        raw = reader.read_range(spec.abs_start, spec.abs_end)
        flat = decode_row(raw, spec.dtype, spec.rows * spec.cols)
        mat = np.asarray(flat.reshape(spec.rows, spec.cols), dtype=np.float32)
        with self._lock:
            self.bytes_fetched += len(raw)
            self._mat_cache[name] = mat
        return mat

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
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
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
        if q_norm_w.shape == (nh * hd,):
            q = rms_norm(q_flat, q_norm_w, cfg.rms_norm_eps).reshape(seq_len, nh, hd)
            k = rms_norm(k_flat, k_norm_w, cfg.rms_norm_eps).reshape(seq_len, nkv, hd)
        else:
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
    out: NDArray[np.float32] = (
        np.transpose(ctx, (1, 0, 2)).reshape(seq_len, nh * hd).astype(np.float32)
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
class MoeTokenOpening:
    """Prover opening for one challenged token's routed Sparse-MoE computation."""

    seq_pos: int
    expert_ids: tuple[int, ...]  # length K = num_experts_per_tok
    expert_weights: tuple[float, ...]  # length K
    expert_mids: NDArray[np.float32]  # [K, moe_intermediate_size] = SiLU(gate_k) * up_k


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
    moe_positions: tuple[int, ...] = ()  # challenged token positions for Sparse MoE layers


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
    mlp_mid: NDArray[np.float32]  # [T, intermediate_size] = SiLU(gate) * up (empty [0,0] on MoE)
    logit_proofs: tuple[LogitAnchorProof, ...]
    moe_openings: tuple[MoeTokenOpening, ...] = ()
    mlp_out_raw: NDArray[np.float32] | None = (
        None  # Pre-post_ffn_norm MLP output for Post-Norm (OLMo-2)
    )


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
    num_moe_pos: int = 2,
) -> LayerAuditChallenge:
    """Derive deterministic Fiat-Shamir (or interactive) challenge bound to `commitment`."""
    c_digest = commitment.digest()
    h = hashlib.sha256(
        _CHALLENGE_DOMAIN + canonical_json_bytes({"commitment": c_digest, "entropy": extra_entropy})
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

    ffn_inter = cfg.resolved_moe_intermediate_size if cfg.is_moe else cfg.intermediate_size
    moe_pos: tuple[int, ...] = ()
    if cfg.is_moe:
        m_set = set(_sample(seq_len, max(1, num_moe_pos - 1)))
        m_set.add(seq_len - 1)
        moe_pos = tuple(sorted(m_set))
        gu_probes = min(num_row_probes, 4)
        dn_probes = min(num_row_probes, 8)
    else:
        gu_probes = num_row_probes
        dn_probes = num_row_probes

    return LayerAuditChallenge(
        commitment_digest=c_digest,
        audited_layer=audited_layer,
        embed_positions=_sample(seq_len, num_embed_probes),
        q_rows=_sample(q_dim, num_row_probes),
        k_rows=_sample(kv_dim, num_row_probes),
        v_rows=_sample(kv_dim, num_row_probes),
        o_rows=_sample(cfg.hidden_size, num_row_probes),
        gate_up_rows=_sample(ffn_inter, gu_probes),
        down_rows=_sample(cfg.hidden_size, dn_probes),
        logit_gen_positions=tuple(sorted(logit_set)),
        neg_vocab_ids=_sample(cfg.vocab_size, num_neg_vocab),
        moe_positions=moe_pos,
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


def _bind_opening_row_challenge(
    challenge: LayerAuditChallenge,
    opening: LayerAuditOpening,
    cfg: TransformerArchConfig,
) -> LayerAuditChallenge:
    """Phase-2 Fiat-Shamir: re-derive intra-layer row probes from opened intermediates.

    Prevents an adaptive prover who committed ghost boundary states `(h_in, h_out)`
    from solving an underdetermined `m x (D - m)` linear system (`lstsq`) over
    unchallenged columns of `mlp_mid`, `expert_mids`, or `attn_out`.
    """
    hasher = hashlib.sha256(b"pome-pole-rows-v0.2:")
    hasher.update(
        canonical_json_bytes(
            {
                "commitment_digest": challenge.commitment_digest,
                "audited_layer": challenge.audited_layer,
                "phase1_q": list(challenge.q_rows),
                "phase1_dn": list(challenge.down_rows),
            }
        )
    )
    for arr in (
        opening.h_in,
        opening.h_out,
        opening.q,
        opening.k,
        opening.v,
        opening.attn_out,
        opening.mlp_mid,
    ):
        hasher.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    if opening.mlp_out_raw is not None:
        hasher.update(np.ascontiguousarray(opening.mlp_out_raw, dtype="<f4").tobytes())
    for mo in opening.moe_openings:
        hasher.update(canonical_json_bytes({"pos": mo.seq_pos, "eids": list(mo.expert_ids)}))
        hasher.update(np.ascontiguousarray(mo.expert_mids, dtype="<f4").tobytes())

    digest = hasher.digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]
    rng = np.random.default_rng(np.random.SeedSequence(words))

    def _sample(limit: int, count: int) -> tuple[int, ...]:
        k = min(limit, count)
        if k <= 0:
            return ()
        return tuple(int(x) for x in sorted(rng.choice(limit, size=k, replace=False).tolist()))

    hd = cfg.resolved_head_dim
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd
    ffn_inter = cfg.resolved_moe_intermediate_size if cfg.is_moe else cfg.intermediate_size

    return LayerAuditChallenge(
        commitment_digest=challenge.commitment_digest,
        audited_layer=challenge.audited_layer,
        embed_positions=challenge.embed_positions,
        q_rows=_sample(q_dim, len(challenge.q_rows)),
        k_rows=_sample(kv_dim, len(challenge.k_rows)),
        v_rows=_sample(kv_dim, len(challenge.v_rows)),
        o_rows=_sample(cfg.hidden_size, len(challenge.o_rows)),
        gate_up_rows=_sample(ffn_inter, len(challenge.gate_up_rows)),
        down_rows=_sample(cfg.hidden_size, len(challenge.down_rows)),
        logit_gen_positions=challenge.logit_gen_positions,
        neg_vocab_ids=challenge.neg_vocab_ids,
        moe_positions=challenge.moe_positions,
    )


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
    require_greedy_dominance: bool = True,
    bind_opening_rows: bool = True,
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
    if bind_opening_rows:
        challenge = _bind_opening_row_challenge(challenge, opening, cfg)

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

    hd = cfg.resolved_head_dim
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd
    has_fused_qkv = store.has(f"{prefix}.self_attn.qkv_proj.weight")
    has_fused_gu = store.has(f"{prefix}.mlp.gate_up_proj.weight")

    # Parallel HTTP Range prefetch for all audited rows & 1D norms (~10-20x speedup)
    prefetch_items: list[tuple[str, int | None]] = [
        (f"{prefix}.post_attention_layernorm.weight", None),
    ]
    if not cfg.post_norm:
        prefetch_items.append((f"{prefix}.input_layernorm.weight", None))
    else:
        prefetch_items.append((f"{prefix}.post_feedforward_layernorm.weight", None))
    if cfg.qk_norm:
        prefetch_items.append((f"{prefix}.self_attn.q_norm.weight", None))
        prefetch_items.append((f"{prefix}.self_attn.k_norm.weight", None))
    if layer == cfg.num_hidden_layers - 1:
        prefetch_items.append(("model.norm.weight", None))
    for pos in challenge.embed_positions:
        prefetch_items.append(("model.embed_tokens.weight", seq[pos]))
    if has_fused_qkv:
        for r in challenge.q_rows:
            prefetch_items.append((f"{prefix}.self_attn.qkv_proj.weight", r))
        for r in challenge.k_rows:
            prefetch_items.append((f"{prefix}.self_attn.qkv_proj.weight", q_dim + r))
        for r in challenge.v_rows:
            prefetch_items.append((f"{prefix}.self_attn.qkv_proj.weight", q_dim + kv_dim + r))
    else:
        for r in challenge.q_rows:
            prefetch_items.append((f"{prefix}.self_attn.q_proj.weight", r))
        for r in challenge.k_rows:
            prefetch_items.append((f"{prefix}.self_attn.k_proj.weight", r))
        for r in challenge.v_rows:
            prefetch_items.append((f"{prefix}.self_attn.v_proj.weight", r))
    for r in challenge.o_rows:
        prefetch_items.append((f"{prefix}.self_attn.o_proj.weight", r))

    if cfg.is_moe:
        active_experts: set[int] = set()
        for mo in opening.moe_openings:
            active_experts.update(int(e) for e in mo.expert_ids)
        for eid in sorted(active_experts):
            if 0 <= eid < cfg.num_experts:
                for j in challenge.gate_up_rows:
                    prefetch_items.append((f"{prefix}.mlp.experts.{eid}.gate_proj.weight", j))
                    prefetch_items.append((f"{prefix}.mlp.experts.{eid}.up_proj.weight", j))
                for r in challenge.down_rows:
                    prefetch_items.append((f"{prefix}.mlp.experts.{eid}.down_proj.weight", r))
    else:
        if has_fused_gu:
            for j in challenge.gate_up_rows:
                prefetch_items.append((f"{prefix}.mlp.gate_up_proj.weight", j))
                prefetch_items.append(
                    (f"{prefix}.mlp.gate_up_proj.weight", cfg.intermediate_size + j)
                )
        else:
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

    # 1. Input RMSNorm (Pre-Norm) or identity (OLMo-2 Post-Norm)
    if cfg.post_norm:
        u_attn = opening.h_in
    else:
        in_norm_w = store.read_vector_1d(f"{prefix}.input_layernorm.weight")
        u_attn = rms_norm(opening.h_in, in_norm_w, cfg.rms_norm_eps)

    # 2. Q / K / V projection spot-checks via HTTP Range (separate or fused qkv_proj)
    for proj_name, mat, rows, fused_offset in (
        ("q_proj", opening.q, challenge.q_rows, 0),
        ("k_proj", opening.k, challenge.k_rows, q_dim),
        ("v_proj", opening.v, challenge.v_rows, q_dim + kv_dim),
    ):
        claimed_cols: list[NDArray[np.float32]] = []
        ref_cols: list[NDArray[np.float32]] = []
        for r in rows:
            if has_fused_qkv:
                w_row = store.read_row_2d(f"{prefix}.self_attn.qkv_proj.weight", fused_offset + r)
            else:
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
    q_norm_w = store.read_vector_1d(f"{prefix}.self_attn.q_norm.weight") if cfg.qk_norm else None
    k_norm_w = store.read_vector_1d(f"{prefix}.self_attn.k_norm.weight") if cfg.qk_norm else None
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

    # 5. Residual + Post-Attention RMSNorm (Pre-Norm vs OLMo-2 Post-Norm)
    post_norm_w = store.read_vector_1d(f"{prefix}.post_attention_layernorm.weight")
    h_mid: NDArray[np.float32]
    u_mlp: NDArray[np.float32]
    if cfg.post_norm:
        h_mid = np.asarray(
            opening.h_in + rms_norm(opening.attn_out, post_norm_w, cfg.rms_norm_eps),
            dtype=np.float32,
        )
        u_mlp = h_mid
    else:
        h_mid = np.asarray(opening.h_in + opening.attn_out, dtype=np.float32)
        u_mlp = rms_norm(h_mid, post_norm_w, cfg.rms_norm_eps)

    if cfg.is_moe:
        # 6-MoE. Routed Sparse MoE router + expert SwiGLU + weighted down_proj check (PoLE-MoE)
        gate_mat = store.read_matrix_2d(f"{prefix}.mlp.gate.weight")
        moe_map = {mo.seq_pos: mo for mo in opening.moe_openings}
        k_top = cfg.num_experts_per_tok
        d_moe = cfg.resolved_moe_intermediate_size
        sw_claimed_m: list[float] = []
        sw_ref_m: list[float] = []
        dn_claimed_m: list[float] = []
        dn_ref_m: list[float] = []

        for pos in challenge.moe_positions:
            mo_opt = moe_map.get(pos)
            if mo_opt is None:
                return _fail(f"layer {layer} missing MoE opening for seq_pos {pos}")
            mo = mo_opt
            if len(mo.expert_ids) != k_top or len(mo.expert_weights) != k_top:
                return _fail(f"layer {layer} invalid MoE top-k length at pos {pos}")
            if len(set(mo.expert_ids)) != k_top or any(
                e < 0 or e >= cfg.num_experts for e in mo.expert_ids
            ):
                return _fail(f"layer {layer} invalid or duplicate MoE expert IDs at pos {pos}")
            if mo.expert_mids.shape != (k_top, d_moe):
                return _fail(f"layer {layer} MoE expert_mids shape mismatch at pos {pos}")

            r_logits = u_mlp[pos].astype(np.float64) @ gate_mat.astype(np.float64).T
            r_shift = r_logits - np.max(r_logits)
            r_probs = np.exp(r_shift) / np.sum(np.exp(r_shift))
            claimed_set = set(mo.expert_ids)
            unclaimed_logits = [r_logits[e] for e in range(cfg.num_experts) if e not in claimed_set]
            max_unclaimed = max(unclaimed_logits) if unclaimed_logits else -1e9
            min_claimed = min(r_logits[e] for e in mo.expert_ids)
            if min_claimed + 0.12 < max_unclaimed:
                return _fail(
                    f"layer {layer} MoE router top-k violation at pos {pos}: "
                    f"min_claimed={min_claimed:.4f} < max_unclaimed={max_unclaimed:.4f}"
                )
            ref_w = np.array([r_probs[e] for e in mo.expert_ids], dtype=np.float64)
            if cfg.norm_topk_prob:
                ref_w = ref_w / (np.sum(ref_w) + 1e-12)
            if not np.allclose(
                np.asarray(mo.expert_weights, dtype=np.float64), ref_w, atol=2.5e-2, rtol=5e-2
            ):
                return _fail(f"layer {layer} MoE router weights mismatch at pos {pos}")
            checks += 1

            u_tok = u_mlp[pos]
            for slot_k, eid in enumerate(mo.expert_ids):
                for j in challenge.gate_up_rows:
                    wg = store.read_row_2d(f"{prefix}.mlp.experts.{eid}.gate_proj.weight", j)
                    wu = store.read_row_2d(f"{prefix}.mlp.experts.{eid}.up_proj.weight", j)
                    g_val = float(np.dot(u_tok, wg))
                    u_val = float(np.dot(u_tok, wu))
                    ref_m = float(silu(np.array([g_val], dtype=np.float32))[0]) * u_val
                    cl_m = float(mo.expert_mids[slot_k, j])
                    # SwiGLU(g)*u has cross-term BF16 rounding |u|*|dg| when g ~ 0 and |u| >> 1
                    # in deep MoE layers; pooled rel_rms enforces tight precision across rows.
                    sw_tol = max(atol * 5.0, 0.25) + max(rtol, 0.08) * (
                        abs(ref_m) + 0.12 * (abs(u_val) + abs(g_val))
                    )
                    if abs(cl_m - ref_m) > sw_tol:
                        return _fail(
                            f"layer {layer} MoE expert {eid} SwiGLU row {j} mismatch at pos {pos}"
                        )
                    sw_claimed_m.append(cl_m)
                    sw_ref_m.append(ref_m)
                    checks += 1

            for r in challenge.down_rows:
                acc = 0.0
                for slot_k, eid in enumerate(mo.expert_ids):
                    wd = store.read_row_2d(f"{prefix}.mlp.experts.{eid}.down_proj.weight", r)
                    acc += float(mo.expert_weights[slot_k]) * float(
                        np.dot(mo.expert_mids[slot_k], wd)
                    )
                ref_h = float(h_mid[pos, r]) + acc
                cl_h = float(opening.h_out[pos, r])
                if abs(cl_h - ref_h) > atol + rtol * abs(ref_h):
                    return _fail(f"layer {layer} MoE down_proj row {r} mismatch at pos {pos}")
                dn_claimed_m.append(cl_h)
                dn_ref_m.append(ref_h)
                checks += 1

        if sw_claimed_m and max_rel_rms > 0.0:
            r_rms = _rel_rms(
                np.asarray(sw_claimed_m, dtype=np.float32), np.asarray(sw_ref_m, dtype=np.float32)
            )
            if r_rms > max_rel_rms * 2.0:
                return _fail(
                    f"layer {layer} MoE SwiGLU rel_rms={r_rms:.5f} > {max_rel_rms * 2.0:.5f} "
                    "(quantization/weight drift detected)"
                )
        if dn_claimed_m and max_rel_rms > 0.0:
            r_rms = _rel_rms(
                np.asarray(dn_claimed_m, dtype=np.float32), np.asarray(dn_ref_m, dtype=np.float32)
            )
            if r_rms > max_rel_rms * 2.0:
                return _fail(
                    f"layer {layer} MoE down_proj rel_rms={r_rms:.5f} > {max_rel_rms * 2.0:.5f} "
                    "(quantization/weight drift detected)"
                )
    else:
        # 6. Dense SwiGLU gate_proj & up_proj spot-checks (separate or fused gate_up_proj)
        sw_claimed: list[NDArray[np.float32]] = []
        sw_ref: list[NDArray[np.float32]] = []
        for j in challenge.gate_up_rows:
            if has_fused_gu:
                w_gate = store.read_row_2d(f"{prefix}.mlp.gate_up_proj.weight", j)
                w_up = store.read_row_2d(
                    f"{prefix}.mlp.gate_up_proj.weight", cfg.intermediate_size + j
                )
            else:
                w_gate = store.read_row_2d(f"{prefix}.mlp.gate_proj.weight", j)
                w_up = store.read_row_2d(f"{prefix}.mlp.up_proj.weight", j)
            u_proj = np.asarray(u_mlp @ w_up, dtype=np.float32)
            ref_mid = np.asarray(
                silu(np.asarray(u_mlp @ w_gate, dtype=np.float32)) * u_proj,
                dtype=np.float32,
            )
            sw_tol_vec = max(atol * 5.0, 0.25) + max(rtol, 0.08) * (
                np.abs(ref_mid) + 0.1 * np.abs(u_proj)
            )
            if np.any(np.abs(opening.mlp_mid[:, j] - ref_mid) > sw_tol_vec):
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
        if cfg.post_norm:
            if opening.mlp_out_raw is None or opening.mlp_out_raw.shape != (
                seq_len,
                cfg.hidden_size,
            ):
                return _fail(
                    f"layer {layer} post_norm requires mlp_out_raw of shape "
                    f"{(seq_len, cfg.hidden_size)}"
                )
            post_ffn_w = store.read_vector_1d(f"{prefix}.post_feedforward_layernorm.weight")
            for r in challenge.down_rows:
                w_down = store.read_row_2d(f"{prefix}.mlp.down_proj.weight", r)
                ref_raw = opening.mlp_mid @ w_down
                if not np.allclose(opening.mlp_out_raw[:, r], ref_raw, atol=atol, rtol=rtol):
                    return _fail(f"layer {layer} down_proj raw row {r} mismatch")
                dn_claimed.append(opening.mlp_out_raw[:, r])
                dn_ref.append(ref_raw)
                checks += 1
            ref_h_out = h_mid + rms_norm(opening.mlp_out_raw, post_ffn_w, cfg.rms_norm_eps)
            if not np.allclose(opening.h_out, ref_h_out, atol=atol, rtol=rtol):
                return _fail(f"layer {layer} post_feedforward_layernorm residual mismatch")
        else:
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
    layer_moe_openings: list[dict[int, MoeTokenOpening]] | None = None
    layer_mlp_out_raw: list[NDArray[np.float32]] | None = None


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

    moe_ops: tuple[MoeTokenOpening, ...] = ()
    if trace.layer_moe_openings is not None and layer < len(trace.layer_moe_openings):
        l_map = trace.layer_moe_openings[layer]
        moe_ops = tuple(l_map[pos] for pos in challenge.moe_positions if pos in l_map)
    raw_mlp = (
        trace.layer_mlp_out_raw[layer].copy()
        if trace.layer_mlp_out_raw is not None and layer < len(trace.layer_mlp_out_raw)
        else None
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
        moe_openings=moe_ops,
        mlp_out_raw=raw_mlp,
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
    """Capture a `LayerTrace` from a live PyTorch HuggingFace causal LM.

    Supports standard GQA (Llama, Qwen2/3, Mistral), fused-QKV/GateUp (Phi-3/Phi-4),
    Post-RMSNorm (OLMo-2), and routed Sparse MoE (Qwen3-MoE, Mixtral).
    """
    import torch

    dev = next(model.parameters()).device
    input_ids = torch.tensor([seq_token_ids], dtype=torch.long, device=dev)
    inner = model.model
    layers = inner.layers
    n_layers = len(layers)
    hf_cfg = model.config
    hd = int(
        getattr(hf_cfg, "head_dim", None) or (hf_cfg.hidden_size // hf_cfg.num_attention_heads)
    )
    q_dim = int(hf_cfg.num_attention_heads) * hd
    kv_dim = int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads)) * hd
    n_exp = int(getattr(hf_cfg, "num_experts", 0) or getattr(hf_cfg, "num_local_experts", 0) or 0)
    k_top = int(getattr(hf_cfg, "num_experts_per_tok", 0) or 0)
    norm_topk = bool(getattr(hf_cfg, "norm_topk_prob", True))

    layer_states: list[NDArray[np.float32]] = []
    qs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    ks: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    vs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    a_outs: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * n_layers
    m_mids: list[NDArray[np.float32]] = [np.empty((0, 0), dtype=np.float32)] * n_layers
    m_raws: list[NDArray[np.float32]] = [np.empty((0, 0), dtype=np.float32)] * n_layers
    layer_moe_ops: list[dict[int, MoeTokenOpening]] = [{} for _ in range(n_layers)]
    final_norm_holder: list[NDArray[np.float32]] = []
    handles: list[Any] = []
    has_post_ffn = False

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
        attn = layer_mod.self_attn
        if hasattr(attn, "qkv_proj"):

            def _qkv_hook(_m: Any, _i: Any, o: Any, i: int = idx) -> None:
                qkv = _to_np(o)
                qs[i] = qkv[:, :q_dim].copy()
                ks[i] = qkv[:, q_dim : q_dim + kv_dim].copy()
                vs[i] = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim].copy()

            handles.append(attn.qkv_proj.register_forward_hook(_qkv_hook))
        else:
            handles.append(
                attn.q_proj.register_forward_hook(
                    lambda _m, _i, o, i=idx: qs.__setitem__(i, _to_np(o))
                )
            )
            handles.append(
                attn.k_proj.register_forward_hook(
                    lambda _m, _i, o, i=idx: ks.__setitem__(i, _to_np(o))
                )
            )
            handles.append(
                attn.v_proj.register_forward_hook(
                    lambda _m, _i, o, i=idx: vs.__setitem__(i, _to_np(o))
                )
            )
        handles.append(
            attn.o_proj.register_forward_hook(
                lambda _m, _i, o, i=idx: a_outs.__setitem__(i, _to_np(o))
            )
        )

        mlp = layer_mod.mlp
        if hasattr(layer_mod, "post_feedforward_layernorm"):
            has_post_ffn = True
        if n_exp > 0 and k_top > 0 and hasattr(mlp, "gate") and hasattr(mlp, "experts"):

            def _moe_exp_pre_hook(
                exp_container: Any, exp_args: tuple[Any, ...], i: int = idx, m_ref: Any = mlp
            ) -> None:
                with torch.no_grad():
                    u_t = exp_args[0].detach()
                    if u_t.dim() == 3:
                        u_t = u_t[0]
                    if len(exp_args) >= 3 and isinstance(exp_args[1], torch.Tensor):
                        # Qwen3MoeExperts.forward(hidden_states, top_k_index, top_k_weights)
                        top_id = exp_args[1].detach()
                        top_w = exp_args[2].detach().float()
                        if top_id.dim() == 3:
                            top_id = top_id[0]
                            top_w = top_w[0]
                    else:
                        if hasattr(m_ref.gate, "weight"):
                            r_logits = torch.nn.functional.linear(u_t, m_ref.gate.weight).float()
                        else:
                            g_out = m_ref.gate(u_t)
                            r_logits = (g_out[0] if isinstance(g_out, tuple) else g_out).float()
                        r_probs = torch.softmax(r_logits, dim=-1)
                        top_w, top_id = torch.topk(r_probs, k=k_top, dim=-1)
                        if norm_topk:
                            top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-12)
                    pos_map: dict[int, MoeTokenOpening] = {}
                    has_3d_gu = hasattr(exp_container, "gate_up_proj")
                    for pos in range(int(u_t.shape[0])):
                        eids = tuple(int(x) for x in top_id[pos].tolist())
                        ews = tuple(float(x) for x in top_w[pos].tolist())
                        mids_list: list[NDArray[np.float32]] = []
                        x_tok = u_t[pos : pos + 1]
                        for eid in eids:
                            if has_3d_gu:
                                gu = torch.nn.functional.linear(
                                    x_tok, exp_container.gate_up_proj[eid]
                                )
                                gate_t, up_t = gu.chunk(2, dim=-1)
                                mid_t = torch.nn.functional.silu(gate_t) * up_t
                            else:
                                exp_mod = exp_container[eid]
                                mid_t = torch.nn.functional.silu(
                                    exp_mod.gate_proj(x_tok)
                                ) * exp_mod.up_proj(x_tok)
                            mids_list.append(_to_np(mid_t).reshape(-1))
                        pos_map[pos] = MoeTokenOpening(
                            seq_pos=pos,
                            expert_ids=eids,
                            expert_weights=ews,
                            expert_mids=np.stack(mids_list).astype(np.float32),
                        )
                    layer_moe_ops[i] = pos_map

            handles.append(
                mlp.experts.register_forward_hook(
                    lambda exp_c, exp_a, _o, i=idx, m_r=mlp: _moe_exp_pre_hook(exp_c, exp_a, i, m_r)
                )
            )
        elif hasattr(mlp, "down_proj"):

            def _down_hook(_m: Any, inp: Any, o: Any, i: int = idx) -> None:
                m_mids[i] = _to_np(inp[0])
                m_raws[i] = _to_np(o)

            handles.append(mlp.down_proj.register_forward_hook(_down_hook))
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
        layer_moe_openings=layer_moe_ops if (n_exp > 0 and k_top > 0) else None,
        layer_mlp_out_raw=m_raws if has_post_ffn else None,
    )
