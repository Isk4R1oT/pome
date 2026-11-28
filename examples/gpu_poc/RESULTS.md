# GPU PoC Results — 2026-11-23

**Hardware:** RTX 3090 24GB (vast.ai, $0.1985/h) · **Model:** Qwen/Qwen3-8B bf16 · **Engine path:** HF transformers, manual greedy decode, eager (see caveat below)

## Verdict matrix (phase 2 verifier, independent reference recomputation)

| Scenario | Verdict |
|---|---|
| honest path (128 tokens, 4 proof chunks) | **VERIFIED-SOFT** — all proofs valid |
| weight substitution (+2% on one mid-stack MLP) | **REJECTED** — proof validation failed |
| transcript token swap (proofs copied) | **REJECTED** — hash chain broken |
| replay (same envelope twice) | **REJECTED** on second presentation |
| request rebinding (envelope attached to another request) | **REJECTED** — request digest mismatch |

`verifier_results.json: ok=true`

## Measured overhead (the publishable numbers)

| Metric | Value |
|---|---|
| Capture overhead (forward hook, per-token row `.cpu()`) | **0.23%** (6.0025s → 6.0162s, 128 tok) |
| Proof computation (CPU, deferred to chunk boundary) | 8.4 ms per 128 tokens |
| Proof size (naive engine, top_k=8) | 1040 B / 128 tok ≈ **8.1 B/token** |
| Independent reference recompute (verifier side) | 128 forwards, 6.4 s |

Reference points: TOPLOC paper claims ~0.26 ms/token commitment cost and 258 B per 32 tokens at topk=128 (≈8 B/token). Our naive engine matches the byte-class at top_k=8; the toploc adapter targets exact interop.

## Caveats (honest)

1. **vLLM V1 runs the model in an EngineCore subprocess** — an in-process torch hook cannot reach it (vLLM 0.34: `model_executor.driver_worker` is an RPC wrapper). This PoC validates the full protocol pipeline on the HF eager forward path (capture point identical to toploc-experiments: `model.model.norm`). The vLLM plugin is specified in `src/pome/instrument/vllm.py`; integration options: worker-side hook registration via vLLM's plugin mechanism, or capture in the engine-core process with IPC export.
2. **toploc interop deferred:** PyPI `toploc 0.1.6` wheel has a torch ABI mismatch on the vllm-openai image (`undefined symbol ... TensorBase::const_data_ptr`). Needs source build against image torch. The naive engine is the PoC reference; adapter audit remains open.
3. Alignment semantics validated for batch=1 greedy eager decode. Continuous batching / CUDA-graph mode is exactly the ring-buffer kernel work tracked in docs/03.
4. The weight-substitution test perturbs weights and recomputes the reference — protocol-level detection, not a bit-flip-in-DRAM test.

## Reproduce

```bash
# on a GPU host
python3 examples/gpu_poc/phase1_server.py --model Qwen/Qwen3-8B --max-tokens 128
python3 examples/gpu_poc/phase2_verifier.py --model Qwen/Qwen3-8B --artifacts poc_artifacts
```

Artifacts of this run: `results/` (rows.npy, envelope.json, manifest.jws, meta.json, verifier_results.json).
