# PoME Protocol Specification v0.2

Normative specification of Proof of Model Execution (PoME). The reference implementation lives in `src/pome/`.

## 1. Model Manifest

A `ModelManifest` cryptographically identifies a model as an immutable set of artifacts. It is serialized as canonical UTF-8 JSON (sorted keys, no whitespace, `allow_nan=False`, `-0.0` normalized to `0.0`) and signed as compact JWS (`EdDSA` / Ed25519).

```json
{
  "pome_manifest_version": "0.1",
  "model_id": "Qwen/Qwen3-8B",
  "model_revision": "f3f49a8",
  "created_at": "2026-12-06T00:00:00Z",
  "weights_merkle_root": "<hex sha256>",
  "weights_files": [
    {"name": "model-00001-of-00004.safetensors", "size": 4151323008, "sha256": "<hex>"}
  ],
  "tokenizer_digest": "<hex>",
  "config_digest": "<hex>",
  "generation_config_digest": "<hex>",
  "quantization": {"format": "none", "bits": 16},
  "proof_profile": {
    "system": "toploc",
    "system_version": "0.2",
    "chunk_size": 32,
    "top_k": 128,
    "max_mismatch_ratio": 0.0,
    "exp_threshold": 38,
    "mean_threshold": 10.0,
    "median_threshold": 8.0
  },
  "publisher": {"kind": "upstream", "key_id": "<16-hex key thumbprint>"}
}
```

Normative rules:
- **Proof profile:** Proof system, version, chunk size, and verification thresholds are signed manifest data, never hidden code constants. The verifier rejects envelopes whose engine or chunk sizes violate `manifest.proof_profile` and fails closed on unknown systems.
- **Weights Merkle root:** Leaves are lexicographically sorted by `name` and hashed with domain prefix `0x00 || canonical_json({name, size, sha256})`. Internal nodes are hashed with `0x01 || left || right`. Unpaired odd nodes are promoted without duplication (preventing CVE-2012-2459 trailing-leaf malleability).
- **`publisher.kind`:** `"upstream"` indicates a manifest signed by the model weights publisher; `"self"` indicates a self-asserted manifest signed by the operator or client. Policies may disallow `"self"` manifests.
- **Signature check:** `verify_signature()` verifies both the Ed25519 JWS signature and that `publisher.key_id` matches the 16-hex SHA-256 thumbprint of the provided public key.

## 2. Response Envelope

Canonical JSON container binding one inference response to a manifest, a request digest, freshness metadata, and proof chunks.

```json
{
  "pome_envelope_version": "0.1",
  "manifest_ref": "<hex sha256 of manifest>",
  "request_digest": "<hex sha256 of canonical request>",
  "tier_hint": "SOFT",
  "engine": {"name": "vllm", "version": "0.25.0", "gpu": "NVIDIA RTX 4090"},
  "issued_at": "2026-12-06T00:00:01Z",
  "nonce": "<server nonce>",
  "client_nonce": "<client challenge nonce>",
  "prev_ref": "<previous envelope chain_head or empty>",
  "attestation": null,
  "chunks": [
    {
      "index": 0,
      "token_count": 32,
      "tokens": "<base64 uint32-be token ids>",
      "proof": "<base64 proof bytes>",
      "prev": "<hex sha256 of chunk_{i-1} or genesis>"
    }
  ],
  "chain_head": "<hex sha256 of last chunk>",
  "signer_key_id": "<optional 16-hex thumbprint>",
  "signature": "<optional base64url Ed25519 signature>"
}
```

Normative rules:
- **Structured genesis hash:** `chunk[0].prev` is `digest_json({label, version, manifest_ref, request_digest, issued_at, nonce, client_nonce, prev_ref, tier_hint, engine, attestation})`. Mutating any metadata field (including `nonce`, `client_nonce`, `issued_at`, `prev_ref`, or `attestation`) invalidates the hash chain.
- **Chunk hash chain:** For $i > 0$, `chunk[i].prev = digest_json(chunk[i-1])`. Empty envelopes and empty chunks (`token_count == 0`) are invalid.
- **`request_digest`:** `digest_json({"prompt_token_ids": [...], "sampling_params": {...}})`. Binds exact token IDs and sampling parameters rather than raw prompt strings.
- **Optional envelope signature:** Providers (or enclaves in Tier FULL) may sign `b"pome-envelope-v0.1:" || canonical_json_bytes(unsigned_dict)` with Ed25519.
- **`tier_hint`:** Advisory only; the verifier always derives the trust tier independently.

## 3. Agent Trajectories

For multi-step agent loops, each call passes the previous envelope's `chain_head` as `prev_ref`. Because `prev_ref` is committed inside the next envelope's genesis hash, `Trajectory.append()` verifies both the envelope's internal hash chain and its linkage to the prior step.

## 4. Proof Engines

Interface (`src/pome/proofs/base.py`):

```python
class ProofEngine(Protocol):
    system_name: str
    system_version: str
    chunk_size: int
    def commit_chunk(self, hidden_states: FloatArray, token_ids: IntArray) -> bytes: ...
    def validate_chunk(self, proof: bytes, hidden_states: FloatArray, token_ids: IntArray) -> None: ...
```

- Every proof chunk carries a **16-byte (128-bit) domain-separated SHA-256 token commitment** over the chunk's `token_ids`, preventing transcript tampering even when recomputed hidden states match.
- `ToplocEngine` wraps Prime Intellect's TOPLOC polynomial congruence scheme (`ProofPoly`, ~8.5 B/token including token commitment at `chunk_size=32`) with fail-closed validation on null proofs and missing result attributes.
- `NaiveCongruenceEngine` provides a zero-dependency CPU reference implementation using set-based top-k magnitude `(uint16 index, int8 value)` matching (immune to rank-boundary cascading).
- `ProjectionEngine` is an experimental manifest-seeded random-projection research baseline.

## 5. Verifier Normative Check Order & Policy

```python
class Tier(StrEnum):
    VERIFIED_FULL = "VERIFIED-FULL"
    VERIFIED_SOFT = "VERIFIED-SOFT"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"
    UNSUPPORTED = "UNSUPPORTED"
```

1. **Manifest trust:** Look up `manifest_ref` -> else `UNSUPPORTED`. Enforce `allow_publisher_self` and verify `manifest.verify_signature()` when trusted publisher keys or `require_manifest_signature` are configured.
2. **Envelope integrity & freshness:** Verify hash chain, optional provider signature, `request_digest`, `expected_client_nonce`, `issued_at` within `freshness_window_seconds`, and unseen `nonce` in bounded TTL cache -> else `REJECTED`.
3. **Profile & activation proofs:** Enforce `manifest.proof_profile` (`system`, `chunk_size`), recompute activations in a single **$O(L)$ prefill pass** (via `PrefillReferenceModel`), verify emitted-token consistency against `lm_head` (including `generated[-1]`), validate every chunk proof, and check **token-weighted** coverage against `policy.required_proof_ratio` -> `VERIFIED-SOFT` / `DEGRADED` / `REJECTED`.
4. **Tier FULL upgrade:** Upgrade `VERIFIED-SOFT` to `VERIFIED-FULL` only if `envelope.attestation` verifies against an injected `AttestationBackend` bound to `envelope.chain_head`.
5. **Policy decision:** `Verdict.meets_policy` compares the derived `tier` against `policy.min_tier`.

## 6. Proof of Resident Weights (PoRW — Zero-Storage Single-Node Auditing)

For single-node consumer-GPU networks where the orchestrator stores **0 GB of checkpoints** and no peer worker holds a duplicate copy of the model (`src/pome/porw.py`):

1. **Zero-storage shard indexing:** The verifier reads only the JSON header of `.safetensors` shards (via `HttpRangeReader` / `LocalFileRangeReader`) to map each 2D weight tensor's exact byte offsets (`BF16`, `F16`, or `F32`).
2. **Sequential Fiat-Shamir MatVec rounds:** Given a `ResidencyChallenge(manifest_ref, seed, tensors, num_openings, max_latency_ms)`, round $t$ derives probe vector $v_t \in \{-1, +1\}^{\text{cols}} / \sqrt{\text{cols}}$ from `SHA-256("pome-porw-vec-v0.1:" || seed || t || H_{t-1})`, computes the full matrix-vector product $y_t = W_t v_t$ in VRAM, and commits to every row via a domain-separated Merkle root $H_t$ (`0x00 || uint32(row) || f32_be(y_t[row])`). Sequential chaining prevents parallelizing or precomputing rounds.
3. **Byte-range spot verification:** Non-interactive Fiat-Shamir openings select `num_openings` random `(round_idx, row_idx)` pairs from `SHA-256("pome-porw-open-v0.1:" || seed || H_0..H_{R-1})`. The verifier checks wall-clock latency `<= max_latency_ms`, verifies Merkle inclusion proofs, fetches **only** those opened rows via HTTP `Range` (~200 KB total), and checks `dot(row, v_t)` within floating-point tolerance.

## 7. Proof of Layer Execution (PoLE — Zero-Storage Full-Depth Execution Audit)

To defeat co-residency substitution (an adversary holding both the target model and a smaller ghost model in VRAM simultaneously) on a **single worker node** with **0 GB verifier storage** and **no TEE** (`src/pome/layer_audit.py`):

1. **Layer commitment chain (~1.3 KB for 40 layers):** For sequence `seq = prompt_token_ids + generated_token_ids[:-1]`, the worker commits to every layer boundary activation matrix $H^{(0)}, \dots, H^{(L)}$ and post-norm $H_{\text{final}}$ via domain-separated per-row Merkle roots `(C_0, ..., C_L, C_final)`.
2. **Input & output anchors:** Verifier verifies probed rows of $C_0$ against `model.embed_tokens.weight` and probed generated positions (always including `generated[-1]`) of $C_{\text{final}}$ against `lm_head.weight` (plus negative vocab rows) via HTTP `Range`.
3. **Random layer transition audit ($C_{\ell^*} \to C_{\ell^*+1}$):** Verifier derives random layer $\ell^* \in \{0, \dots, L-1\}$ from the commitment. Prover opens ONLY layer $\ell^*$'s boundary states and intermediates (`H_in, H_out, Q, K, V, attn_out, mlp_mid`). The CPU verifier verifies `H_in -> C_{l*}` and `H_out -> C_{l*+1}`, fetches 1D RMSNorm weights + $k$ random rows of `q/k/v/o/gate/up/down` via HTTP `Range` (~1.5 MB total), recomputes exact causal RoPE + GQA Attention and SwiGLU on CPU, and rejects any mismatch. Because $C_0$ is anchored to the true prompt and $C_{\text{final}}$ to the returned output, a ghost-model substitution breaks all $L$ layer transitions and is caught on a single audit with 0 GB local storage.


