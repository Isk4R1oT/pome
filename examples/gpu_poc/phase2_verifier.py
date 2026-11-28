"""Phase 2 (verifier side): recompute reference activations with HF
transformers, verify the phase-1 envelope through the PoME Verifier, and run
the adversarial matrix (weight substitution, token swap, replay).

Must run as a SEPARATE process from phase 1 so vLLM's VRAM is released.

    python phase2_verifier.py --model Qwen/Qwen3-8B --artifacts poc_artifacts
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--artifacts", type=Path, default=Path("poc_artifacts"))
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tamper-scale", type=float, default=0.02)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    from pome.envelope import EnvelopeChunk, ResponseEnvelope, request_digest
    from pome.manifest import ModelManifest
    from pome.proofs.naive import NaiveCongruenceEngine
    from pome.verifier import DictManifestRegistry, Tier, Verdict, Verifier

    tokens = json.loads((args.artifacts / "tokens.json").read_text())
    envelope = ResponseEnvelope.from_json((args.artifacts / "envelope.json").read_text())
    manifest = ModelManifest.from_jws((args.artifacts / "manifest.jws").read_text())
    meta = json.loads((args.artifacts / "meta.json").read_text())
    prompt_ids = meta["prompt_token_ids"]

    def reference_rows(model) -> np.ndarray:  # noqa: ANN001
        """Row i = final-norm output for prompt+tokens[:i] (same capture point
        as phase 1: hook on model.model.norm)."""
        rows: list = []

        def hook(_module: object, _inputs: object, output: object) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            rows.append(hidden[0, -1, :].detach().float().cpu().numpy())

        handle = model.model.norm.register_forward_hook(hook)
        try:
            for i in range(len(tokens)):
                prefix = prompt_ids + tokens[:i]
                with torch.no_grad():
                    model(torch.tensor([prefix], device=model.device))
        finally:
            handle.remove()
        return np.stack(rows)

    print("loading reference model (HF, bf16)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    start = time.perf_counter()
    rows = reference_rows(model)
    reference_s = time.perf_counter() - start
    print(f"reference rows: {rows.shape} in {reference_s:.1f}s", flush=True)

    class RowsReference:
        def __init__(self, stored: np.ndarray) -> None:
            self._stored = stored
            self._offset = 0

        def last_hidden_states_for_chunk(
            self,
            prompt_token_ids: list[int],
            chunk_token_ids: tuple[int, ...],
            preceding_generated: list[int],
        ) -> np.ndarray:
            n = len(chunk_token_ids)
            part = self._stored[self._offset : self._offset + n]
            self._offset += n
            return part

    def fresh_verifier() -> Verifier:
        return Verifier(registry=DictManifestRegistry({manifest.digest(): manifest}))

    def run_check(name: str, env: ResponseEnvelope, ref_rows: np.ndarray) -> Verdict:
        verifier = fresh_verifier()
        verdict = verifier.verify(
            env,
            env.request_digest,
            RowsReference(ref_rows),
            NaiveCongruenceEngine(chunk_size=args.chunk_size, top_k=args.top_k),
        )
        print(f"{name}: {verdict.tier} — {verdict.reason} {verdict.coverage}", flush=True)
        return verdict

    results: dict[str, str] = {}

    # 1. honest path
    v = run_check("honest", envelope, rows)
    results["honest"] = str(v.tier)

    # 2. weight substitution: perturb one MLP, recompute reference
    print("tampering weights (one MLP, +2%)...", flush=True)
    with torch.no_grad():
        layer = model.model.layers[len(model.model.layers) // 2]
        for param in layer.mlp.parameters():
            param.mul_(1.0 + args.tamper_scale)
    tampered_rows = reference_rows(model)
    v = run_check("weight_substitution", envelope, tampered_rows)
    results["weight_substitution"] = str(v.tier)

    # 3. transcript token swap (proofs copied as-is)
    swapped = list(envelope.chunks[0].token_ids)
    swapped[0] = swapped[0] + 1
    chunk0 = EnvelopeChunk(
        index=0,
        token_ids=tuple(swapped),
        proof=envelope.chunks[0].proof,
        prev_digest=envelope.chunks[0].prev_digest,
    )
    swapped_env = ResponseEnvelope(
        manifest_ref=envelope.manifest_ref,
        request_digest=envelope.request_digest,
        chunks=(chunk0, *envelope.chunks[1:]),
        issued_at=envelope.issued_at,
        nonce=envelope.nonce,
        tier_hint=envelope.tier_hint,
        engine_name=envelope.engine_name,
        engine_version=envelope.engine_version,
        engine_gpu=envelope.engine_gpu,
    )
    verifier = fresh_verifier()
    v = verifier.verify(
        swapped_env,
        swapped_env.request_digest,
        RowsReference(rows.copy()),
        NaiveCongruenceEngine(chunk_size=args.chunk_size, top_k=args.top_k),
    )
    print(f"token_swap: {v.tier} — {v.reason}", flush=True)
    results["token_swap"] = str(v.tier)

    # 4. replay through the same verifier instance
    verifier = fresh_verifier()
    engine_fresh = NaiveCongruenceEngine(chunk_size=args.chunk_size, top_k=args.top_k)
    v1 = verifier.verify(
        envelope, envelope.request_digest, RowsReference(rows.copy()), engine_fresh
    )
    v2 = verifier.verify(
        envelope, envelope.request_digest, RowsReference(rows.copy()), engine_fresh
    )
    print(f"replay first={v1.tier} second={v2.tier}", flush=True)
    results["replay_first"] = str(v1.tier)
    results["replay_second"] = str(v2.tier)

    # 5. request rebinding
    verifier = fresh_verifier()
    v = verifier.verify(
        envelope,
        request_digest(prompt_ids, {"temperature": 1.0}),
        RowsReference(rows.copy()),
        engine_fresh,
    )
    print(f"request_rebinding: {v.tier} — {v.reason}", flush=True)
    results["request_rebinding"] = str(v.tier)

    ok = (
        results["honest"] == Tier.VERIFIED_SOFT
        and results["weight_substitution"] == Tier.REJECTED
        and results["token_swap"] == Tier.REJECTED
        and results["replay_second"] == Tier.REJECTED
        and results["request_rebinding"] == Tier.REJECTED
    )
    summary = {
        "ok": ok,
        "results": results,
        "reference_rows_s": round(reference_s, 2),
        "n_chunks": len(envelope.chunks),
        "tokens": len(tokens),
    }
    (args.artifacts / "verifier_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
