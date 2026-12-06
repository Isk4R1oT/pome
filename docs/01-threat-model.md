# PoME Threat Model v0.2

## Actors

- **Operator** — owns the inference service and GPUs. May substitute weights, tokenizer, config, or quantization; swap the serving runtime; read prompts; or attempt to forge proofs without running the claimed model.
- **Client** — sends an inference request and wants to verify that the claimed model actually processed their exact prompt and generated the returned response.
- **Verifier** — holds a reference copy of the model pinned by the manifest (either the client itself or a trusted auditing party). In Tier SOFT, the verifier sees the prompt and transcript; this is the trade-off for hardware-free verification.

## What Tier SOFT Protects Against

| Attack | Defense Mechanism |
|---|---|
| Weight substitution (smaller model, fine-tune, or silent quantization downgrade) | Activation proofs (TOPLOC polynomial congruences or set-based top-k) diverge on reference recomputation -> `REJECTED` |
| Tokenizer / config / generation-config tampering | Signed `ModelManifest` binds all artifact SHA-256 digests and weights Merkle root |
| Prompt substitution / request rebinding | `request_digest` is bound into the envelope genesis hash AND `prompt_token_ids` are passed to reference recomputation |
| Transcript tampering, reordering, or chunk splicing | Hash chain over chunks + 128-bit domain-separated token commitment inside every proof chunk |
| Last-token / 1-token arbitrary forgery | `PrefillReferenceModel.verify_emitted_tokens()` checks every emitted token (including `generated[-1]`) against `lm_head(ref_hidden)` |
| Envelope replay or metadata tampering (`nonce`, `client_nonce`, `issued_at`, `prev_ref`) | All header metadata is hashed into the genesis digest; client checks `client_nonce`, `freshness_window_seconds`, and bounded TTL nonce cache |
| Coverage-ratio stuffing (empty / micro-chunk padding) | Proof coverage is weighted by **token count**, empty chunks are forbidden, and chunk size is bounded by `manifest.proof_profile.chunk_size` |
| No-VRAM / disk-offload / CPU-emulated ghost worker (single-node, 0-GB verifier) | **PoRW (`pome.porw`)**: sequential Fiat-Shamir MatVec commitments over full weight tensors under a VRAM memory-bandwidth deadline, audited via ~200 KB HTTP `Range` row fetches against `.safetensors` shards |
| Co-residency substitution (oversized GPU holds both 14B and 0.6B in VRAM, answers prompts with 0.6B; single-node, 0-GB verifier, no TEE) | **PoLE (`pome.layer_audit`)**: ~1.3 KB Merkle commitment chain across all $L$ layer boundaries (`C_0..C_L, C_final`), anchored to `embed_tokens` and `lm_head` (including final token), with random layer $\ell^*$ transition (`RMSNorm` + `Q/K/V/O` + exact causal RoPE/GQA Attention + SwiGLU `gate/up/down`) verified directly against `.safetensors` rows via ~1.5 MB HTTP `Range` requests on CPU |
| Denial of service / availability | Out of scope (cannot be solved cryptographically) |

## Explicit Non-Guarantees in Tier SOFT

1. **Speculative / ghost-assisted substitution ("cheap model generates, target model prefills at the end"):** Mitigated via incremental per-chunk stream commitments (forcing target forward passes on every micro-chunk, eliminating economic gain) plus rotated canary tasks and `lm_head` dominance checks (see `03-verification-scheme.md`).
2. **Prompt confidentiality:** Without a hardware TEE, the operator sees plaintext prompts.
3. **Runtime / hardware integrity:** Self-asserted `engine` metadata carries no security guarantee in Tier SOFT.
4. **Semantic output quality:** Proofs verify computational identity, not helpfulness or factuality.
5. **Adversarial unstable-prompt mining:** Crafting prompts near numerical decision boundaries remains an open research problem for statistical proofs.

## Tier FULL (NVIDIA Confidential Computing + CPU TEE)

Tier FULL addresses items 2 and 3 by combining GPU NRAS attestation with CPU TEE guest measurements (Intel TDX / AMD SEV-SNP) covering the runtime and manifest, signing envelopes from an enclave-resident key and binding the `AttestationBlock` to `envelope.chain_head`. The protocol interface and verifier upgrade path are implemented; production NRAS/nvtrust backend integration requires H100+/B200 CC hardware and is tracked on the roadmap.

## Adversary Model

PoME targets a **rationally motivated operator** (such as an untrusted commercial proxy or a decentralized consumer-GPU worker) for whom cheating must be made economically unprofitable through detection probability $d$ and reputation/slashing penalties $S$. Against an unbounded adaptive adversary, Tier SOFT provides post-hoc detection rather than prevention.
