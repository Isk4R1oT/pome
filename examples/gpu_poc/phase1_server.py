"""Phase 1 (server side): generate with HF transformers (manual greedy decode),
capture last-norm rows via a forward hook, build a PoME envelope, save
artifacts for the verifier phase.

Note on vLLM: vLLM 0.34 (V1) runs the model inside an EngineCore subprocess,
so an in-process torch hook cannot reach it. This PoC validates the full PoME
pipeline on a plain HF forward path (identical capture point to
toploc-experiments: model.model.norm). The vLLM plugin path is specified in
src/pome/instrument/vllm.py and is the integration next step.

Run on a GPU host:
    python phase1_server.py --model Qwen/Qwen3-8B --max-tokens 128

Artifacts (--out, default poc_artifacts/):
    rows.npy       float32 [n_generated, hidden]; row[i] predicted token i
    tokens.json    generated token ids
    manifest.jws   signed PoME model manifest (SELF publisher, in-script key)
    envelope.json  PoME response envelope with naive proofs
    meta.json      timing: baseline vs capture overhead, proof commit time
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pome.manifest import ModelManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--prompt",
        default="Explain in a few sentences how Merkle trees commit to ordered data.",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("poc_artifacts"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pome.envelope import ResponseEnvelope, request_digest
    from pome.instrument.base import ProofCapture
    from pome.proofs.naive import NaiveCongruenceEngine

    args.out.mkdir(parents=True, exist_ok=True)
    engine = NaiveCongruenceEngine(chunk_size=args.chunk_size, top_k=args.top_k)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_token_ids = tokenizer.encode(args.prompt)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    def greedy_decode(max_tokens: int) -> list[int]:
        input_ids = torch.tensor([prompt_token_ids], device=model.device)
        generated: list[int] = []
        for _ in range(max_tokens):
            with torch.no_grad():
                out = model(input_ids)
            next_id = int(torch.argmax(out.logits[0, -1, :]).item())
            generated.append(next_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_id]], device=model.device)], dim=1
            )
        return generated

    # warm-up, then timed baseline WITHOUT capture
    greedy_decode(8)
    start = time.perf_counter()
    baseline_tokens = greedy_decode(args.max_tokens)
    baseline_s = time.perf_counter() - start

    # timed run WITH capture
    capture = ProofCapture(engine)
    capture.attach(model)
    start = time.perf_counter()
    generated = greedy_decode(args.max_tokens)
    with_hook_s = time.perf_counter() - start
    rows = capture.take_rows()[: len(generated)]
    capture.detach()

    if generated != baseline_tokens:
        raise RuntimeError("greedy decode is not deterministic between passes")

    commit_start = time.perf_counter()
    chunks = capture.build_chunks(rows, generated)
    commit_s = time.perf_counter() - commit_start

    manifest = _build_manifest(args.model)
    envelope = ResponseEnvelope.assemble(
        manifest_ref=manifest.digest(),
        request_digest=request_digest(
            prompt_token_ids, {"temperature": 0.0, "max_tokens": args.max_tokens}
        ),
        chunks=chunks,
        nonce="poc-nonce-0001",
        engine_name="hf-manual",
        engine_version="transformers-greedy",
        engine_gpu=_gpu_name(),
        issued_at="2026-11-23T12:00:00Z",
    )

    np.save(args.out / "rows.npy", np.stack(rows))
    (args.out / "tokens.json").write_text(json.dumps(generated))
    (args.out / "manifest.jws").write_text(manifest.signed_jws())
    (args.out / "envelope.json").write_text(envelope.to_json())
    (args.out / "meta.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "prompt": args.prompt,
                "prompt_token_ids": prompt_token_ids,
                "n_generated": len(generated),
                "chunk_size": args.chunk_size,
                "top_k": args.top_k,
                "baseline_s": round(baseline_s, 4),
                "with_hook_s": round(with_hook_s, 4),
                "capture_overhead_pct": round((with_hook_s - baseline_s) / baseline_s * 100, 2),
                "tokens_per_s_baseline": round(len(baseline_tokens) / baseline_s, 2),
                "proof_commit_s": round(commit_s, 4),
                "proof_bytes": sum(len(p) for _, p in chunks),
            },
            indent=2,
        )
    )
    print(json.dumps({"status": "ok", "n_generated": len(generated), "out": str(args.out)}))


def _build_manifest(model_id: str) -> ModelManifest:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from pome.manifest import PublisherKind

    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snapshot = next(cache.glob(f"models--{model_id.replace('/', '--')}/snapshots/*"))
    private_key = Ed25519PrivateKey.generate()
    manifest = ModelManifest.build(
        model_dir=snapshot,
        model_id=model_id,
        model_revision="poc",
        publisher_kind=PublisherKind.SELF,
        public_key=private_key.public_key(),
    )
    manifest.sign(private_key)
    return manifest


def _gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0)


if __name__ == "__main__":
    main()
