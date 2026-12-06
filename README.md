# PoME — Proof of Model Execution

An open protocol and serving-engine instrumentation kit for **verifiable open-weight LLM inference** without requiring specialized confidential hardware (Tier SOFT), with an optional upgrade path for hardware attestation (Tier FULL).

PoME closes the gap between academic activation-proof schemes (such as [TOPLOC](https://arxiv.org/abs/2501.16007)) and real production serving engines: **CUDA-graph-safe, zero-sync activation capture** for **vLLM V1 (Model Runner V2 & V1)** and **SGLang** under continuous batching, chunked prefill, prefix caching, and speculative decoding — paired with a client-side verification SDK (`PrefillReferenceModel` single-pass $O(L)$ verification + emitted-token `lm_head` checks).

## Why PoME?

When you buy open-weight LLM tokens from a third-party API proxy or a decentralized consumer-GPU network (RTX 3090/4090/5090, which lack NVIDIA Confidential Computing), there is a strong economic incentive for silent **model substitution** or **precision downgrading** (serving a smaller or aggressively quantized model while billing for the full-precision checkpoint).

- **Hardware TEEs alone** (H100/B200 CC + TDX/SNP) exclude consumer GPUs and most mid-tier hosting providers.
- **Zero-knowledge ML proofs (zkML)** incur $10^2\text{--}10^4\times$ prover overhead and break under floating-point nondeterminism.
- **PoME Tier SOFT** combines signed model manifests, activation proofs (~8.5 B/token with TOPLOC + 128-bit token commitment), single-pass $O(L)$ prefill recomputation, and emitted-token checks to detect weight, quantization, prompt, and transcript substitution on commodity GPUs.

## Trust Tiers

| Tier | Hardware | Root of Trust | Guarantee |
|---|---|---|---|
| `VERIFIED-FULL` | NVIDIA CC (H100+) + CPU TEE (TDX/SNP) | Hardware attestation bound to `chain_head` + activation proofs | Environment integrity + model identity + prompt confidentiality *(backend roadmap)* |
| `VERIFIED-SOFT` | Any GPU | Activation proofs + $O(L)$ prefill recomputation + `lm_head` token checks | Transcript is consistent with manifest weights and prompt |
| `DEGRADED` | Any GPU | Partial token proof coverage or structural-only checks | Envelope structure valid, proof coverage below policy |
| `REJECTED` | — | — | Proof divergence, token forgery, broken chain, replay, or stale timestamp |
| `UNSUPPORTED` | — | — | Unknown or untrusted manifest |

The trust tier is **always derived independently by the client verifier**; `tier_hint` from the server is advisory only.

## Architecture

![PoME v0.2 Verification Architecture](docs/img/fig1_architecture.png)

```text
src/pome/
├── manifest.py          # ModelManifest: domain-separated Merkle root, JWS (Ed25519), ProofProfile
├── porw.py              # PoRW: 0-GB-verifier VRAM residency proof (.safetensors HTTP Range + Fiat-Shamir)
├── layer_audit.py       # PoLE: 0-GB-verifier full-depth layer execution audit (kills co-residency, no TEE)
├── envelope.py          # ResponseEnvelope: metadata-bound genesis hash chain, optional Ed25519 signature
├── canonical.py         # Deterministic UTF-8 JSON canonicalization (strict finite floats)
├── verifier.py          # Verifier SDK, Policy engine, single-pass O(L) PrefillReferenceModel
├── trajectory.py        # Multi-step agent trajectory chaining (prev_ref bound into genesis)
├── attestation.py       # Tier FULL attestation block + backend interface (bound to chain_head)
├── audit.py             # CSPRNG reputation-adaptive audit scheduler
├── receipts.py          # Domain-separated Ed25519 signed verification receipts
├── registry.py          # Append-only hash-chained manifest transparency log
├── pool.py              # Signed confidential canary pools
├── rating.py            # Deterministic provider honesty scoring formula
├── client.py            # CloudClient SDK (with key pinning & local verification)
├── proofs/
│   ├── base.py          # ProofEngine protocol + 128-bit domain-separated token commitments
│   ├── toploc.py        # Fail-closed TOPLOC adapter with token commitment binding
│   ├── naive.py         # Set-based top-k magnitude reference engine (zero-dep CPU)
│   └── projection.py    # Experimental manifest-seeded random projection baseline
└── instrument/
    ├── _capture_store.py # Thread-safe, bounded-memory store with chunked-prefill filtering
    ├── vllm_plugin.py    # Opt-in vLLM V1 (MRV2 & MRV1) CUDA-graph-safe capture plugin
    ├── vllm_server.py    # Capture-enabled vLLM launcher
    ├── sglang_plugin.py  # SGLang CUDA-graph-safe capture plugin (LogitsProcessor hook)
    └── sglang_ext/       # SGLANG_EXTERNAL_MODEL_PACKAGE entry point
```

## Quickstart

### Installation

```bash
pip install pome-verify
# With PyTorch / Transformers engine instrumentation:
pip install "pome-verify[instrument]"
# With TOPLOC proof engine (build from source):
pip install git+https://github.com/PrimeIntellect-ai/toploc.git
```

### Provider Side (vLLM / SGLang)

The vLLM plugin is **strictly opt-in** (`POME_ENABLE=1`), so installing `pome-verify` never patches unrelated vLLM processes.

```bash
# vLLM V1 (MRV2 / MRV1) — sets POME_ENABLE=1 automatically:
python -m pome.instrument.vllm_server \
  --model Qwen/Qwen3-8B \
  --port 8000 \
  --max-num-seqs 16

# SGLang:
SGLANG_EXTERNAL_MODEL_PACKAGE=pome.instrument.sglang_ext \
  python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 8000
```

> **Note:** `vllm_server` runs the capture-enabled inference backend. See `examples/trust_demo/provider.py` for an end-to-end gateway example that attaches PoME envelopes to responses.

### Client-Side Verification

```python
from pome import ModelManifest, Policy, PrefillReferenceModel, Verifier
from pome.proofs import ToplocEngine
from pome.verifier import DictManifestRegistry

verifier = Verifier(
    registry=DictManifestRegistry({manifest.digest(): manifest}),
    trusted_publisher_keys={manifest.publisher_key_id: publisher_pub_key},
    policy=Policy(require_manifest_signature=True),
)

reference = PrefillReferenceModel(hf_reference_model, token_top_k=8)
engine = ToplocEngine.from_profile(manifest.proof_profile)

verdict = verifier.verify(
    envelope,
    expected_request_digest,
    reference=reference,
    engine=engine,
    prompt_token_ids=prompt_ids,
    expected_client_nonce=client_nonce,
)
# verdict.tier: VERIFIED-SOFT / DEGRADED / REJECTED / UNSUPPORTED
# verdict.meets_policy: bool
```

## Development & Tests

```bash
pip install -e ".[dev]"
ruff check src/ tests/
mypy src/pome
pytest -q
```

## Empirical Benchmarks (NVIDIA L4, Qwen/Qwen3-8B, vLLM 0.34.0)

Measured end-to-end on a single **NVIDIA L4 (22 GB VRAM)** against live **HuggingFace Hub** (`Qwen/Qwen3-8B`, 16 GB, 36 layers, 5 shards; plus co-resident `Qwen/Qwen3-0.6B`) and **`vLLM 0.34.0`** (BF16, `torch.compile` AOT, `PIECEWISE` + `FULL` CUDA graphs, chunked prefill `max-num-batched-tokens=512`, prefix caching, 5 waves of unique prompts):

### Serving Engine Overhead (`vLLM 0.34.0` Stock vs PoME)

| Concurrency | Stock vLLM (tok/s) | PoME vLLM (tok/s) | Δ Throughput | Stock TPOT (p50) | PoME TPOT (p50) |
|---:|---:|---:|---:|---:|---:|
| `c = 1` | `16.6 ± 0.0` | `16.6 ± 0.0` | **0.00%** | `59.77 ms` | `59.82 ms` (`+0.05 ms`) |
| `c = 4` | `62.2 ± 0.0` | `62.1 ± 0.0` | **-0.16%** | `62.90 ms` | `62.96 ms` (`+0.06 ms`) |
| `c = 8` | `122.9 ± 0.1` | `122.7 ± 0.0` | **-0.16%** | `63.39 ms` | `63.46 ms` (`+0.07 ms`) |
| `c = 16` | `239.4 ± 0.1` | `239.2 ± 0.2` | **-0.08%** | `63.90 ms` | `63.96 ms` (`+0.06 ms`) |

- **CUDA graph memory:** `0.13 GiB` / `3 s` capture in both stock and PoME (zero extra VRAM, AOT `torch.compile` cache preserved).
- **Live activation congruence (`vLLM 0.34.0` CUDA graphs ↔ HF `PrefillReferenceModel`, 32 tokens):** `min_cos = 0.999569`, `mean_cos = 0.999892`, 784-byte proof verified (`validate_chunk` PASS, 1-token forgery REJECTED).
- **Chunked prefill & concurrency alignment:** `>1024`-token prompt split across 3+ prefill chunks captured exact `(32, 4096)` output rows; 3 concurrent identical prompts produced 3 isolated `.npy` files with `max_abs_diff = 0.0`.
- **Single-pass $O(L)$ `PrefillReferenceModel` (128 tokens on 8B):** **`101.67 ms`** vs `8,570.67 ms` autoregressive decode (**`84.3×` faster**).

![vLLM 0.34.0 Stock vs PoME Overhead](docs/img/fig4_vllm_overhead.png)

### Zero-Storage Verification (`0 GB` on Verifier, Live HF HTTP `206 Range`)

![PoRW Latency Across Memory Tiers](docs/img/fig3_porw_bandwidth.png)

- **PoRW (VRAM Residency, 12 rounds, `1,987 MB` real weights):** GPU VRAM **`30.68 ms`** vs CPU RAM `89.34 ms` (**2.9× slower**), PCIe H2D-RAM `229.61 ms` (**7.5× slower**), cold NVMe SSD `1,872.15 ms` (**61.0× slower**). Verifier fetches **`240.0 KB`** from HF Hub (`1.07 s`).
- **PoLE (Full-Depth Layer Audit, `1.33 MB` = `0.008%` of 16 GB model, `3.5 s` cold over HF Hub):**
  - **Honest BF16 (8 random layers):** **8/8 PASS (0% FPR)**, `q_proj`/`v_proj` `rel_rms = 0.0024–0.0035`.
  - **Co-residency ghost attack** (both 8B + 0.6B in 16.38 GB VRAM; passes standalone PoRW): **CAUGHT** immediately.
  - **Silent quantization downgrade:** **INT8 per-channel** (`rel_rms = 0.0082–0.0116`), **FP8 E4M3** (`0.0207–0.0337`), and **INT4-g128** (`0.116–0.152`) — **all CAUGHT**.
  - **Hidden LoRA (`r = 16`):** caught at `rel ≥ 0.03` Frobenius norm (`0.0224+`).

![PoLE Silent Quantization and LoRA Sensitivity](docs/img/fig2_pole_sensitivity.png)

## Current Status & Honest Boundaries

- **Implemented and verified on real GPU:** Hardened protocol v0.2 (domain-separated Merkle roots, metadata-bound genesis hash chain, token-weighted proof coverage, 128-bit token commitments, fail-closed TOPLOC adapter, set-based top-k reference engine, single-pass $O(L)$ `PrefillReferenceModel` with `lm_head` final-token checks, **PoRW** zero-storage VRAM residency proofs, **PoLE** zero-storage single-node full-depth layer execution audit, and opt-in `vLLM 0.34+` MRV2/MRV1 and SGLang capture plugins).
- **Information-theoretic boundary of 0-GB `lm_head` sampling:** In PoLE, random-token forgery on the final emitted token `generated[-1]` is caught by sampling negative `lm_head` rows, whereas a targeted `top-2` swap on `generated[-1]` requires full `lm_head` access (covered by `PrefillReferenceModel`) or ZK-argmax.
- **Not yet implemented:** Production NVIDIA Confidential Computing (NRAS/nvtrust + TDX/SNP) backend for `VERIFIED-FULL`; multi-GPU TP/PP hardware validation; OpenAI-native streaming gateway integration.

## Documentation

- [`docs/01-threat-model.md`](docs/01-threat-model.md) — Threat model and explicit Tier SOFT non-guarantees
- [`docs/02-protocol-spec.md`](docs/02-protocol-spec.md) — Normative protocol specification
- [`docs/03-verification-scheme.md`](docs/03-verification-scheme.md) — Three-speed verification and auditing economics
- [`docs/07-speculative-decoding.md`](docs/07-speculative-decoding.md) — Speculative decoding attestation boundaries

## License

[Apache-2.0](LICENSE)
