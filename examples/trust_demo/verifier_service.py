"""Verifier-side service: the client. Owns the reference model, the canary
pool, and the trust verdicts. Talks to a provider over OpenAI-compatible HTTP.

Because control tasks live HERE, a dishonest provider cannot tell canaries
from real user traffic — it can only choose to behave honestly or fail them.

Endpoints:
  POST /v1/chat/completions   user-facing; injects canaries, verifies, annotates
  GET  /trust/state           verdict log + counters
  GET  /                      demo UI
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pome.envelope import ResponseEnvelope, request_digest
from pome.manifest import ModelManifest
from pome.proofs.naive import NaiveCongruenceEngine
from pome.verifier import DictManifestRegistry, Policy, Tier, Verifier

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_REF_LOCK = threading.Lock()

UPLOAD_DIR = Path(__file__).parent


@dataclass
class RowsRef:
    stored: np.ndarray
    offset: int = 0

    def last_hidden_states_for_chunk(
        self,
        prompt_token_ids: list[int],
        chunk_token_ids: tuple[int, ...],
        preceding_generated: list[int],
    ) -> np.ndarray:
        n = len(chunk_token_ids)
        part = self.stored[self.offset : self.offset + n]
        self.offset += n
        return part


@dataclass
class Log:
    entries: list[dict[str, Any]] = field(default_factory=list)
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "requests": 0,
            "verified_soft": 0,
            "rejected": 0,
            "degraded": 0,
            "canaries": 0,
            "canary_failed": 0,
        }
    )


class Client:
    """The party that trusts nothing on the provider side."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.log = Log()
        self._receipt_material: dict[str, Any] = {}
        self.attestation_backend: Any = None
        if getattr(args, "attestation_backend", None):
            from pome.attestation import StaticKeyBackend

            self.attestation_backend = StaticKeyBackend(args.attestation_backend)
        if args.proof_engine == "toploc":
            from pome.proofs.toploc import ToplocEngine

            self.engine = ToplocEngine(chunk_size=32)
        else:
            self.engine = NaiveCongruenceEngine(chunk_size=32, top_k=args.top_k)
        self._load_reference()
        if args.canary_probability > 0:
            self._precompute_canaries()

    def _load_reference(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model)
        self.reference = AutoModelForCausalLM.from_pretrained(
            self.args.model, dtype=torch.bfloat16, device_map="cuda"
        )
        self.reference.eval()

    def reference_rows(self, prompt_ids: list[int], generated: list[int]) -> np.ndarray:
        import torch

        rows: list = []

        def hook(_m: object, _i: object, o: object) -> None:
            hidden = o[0] if isinstance(o, tuple) else o
            rows.append(hidden[0, -1, :].detach().float().cpu().numpy())

        # concurrent verifications share the reference model: hooks of different
        # requests would fire on each other's forwards without serialization
        with _REF_LOCK:
            handle = self.reference.model.norm.register_forward_hook(hook)
            try:
                for i in range(len(generated)):
                    with torch.no_grad():
                        self.reference(torch.tensor([prompt_ids + generated[:i]], device="cuda"))
            finally:
                handle.remove()
        return np.stack(rows)

    def _precompute_canaries(self) -> None:
        import torch

        self.canaries: list[dict[str, Any]] = []
        pool_path = Path(__file__).parent / "canary_pool.json"
        if pool_path.exists():
            prompts = [
                {"prompt": c["prompt"], "expected_prefix": c["expected_prefix"]}
                for c in json.loads(pool_path.read_text())
            ]
        else:
            prompts = [
                {"prompt": p_, "expected_prefix": None}
                for p_ in [
                    "What is the capital of France? Answer with one word.",
                    "Compute 17 * 23. Answer with the number only.",
                    "Name the chemical symbol for gold. One word.",
                    "What is 2+2? Answer with the number only.",
                ]
            ]
        for item in prompts:
            prompt = item["prompt"]
            if item.get("expected_prefix") is not None and "ids" not in item:
                ids = self.tokenizer.encode(
                    self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                self.canaries.append(
                    {"prompt": prompt, "expected_prefix": item["expected_prefix"], "ids": ids}
                )
                continue
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            ids = item.get("ids") or self.tokenizer.encode(text)
            if item.get("expected_prefix") is not None:
                self.canaries.append(
                    {"prompt": prompt, "expected_prefix": item["expected_prefix"], "ids": ids}
                )
                continue
            with torch.no_grad():
                gen = self.reference.generate(
                    torch.tensor([ids], device="cuda"),
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            prefix = gen[0, len(ids) :].tolist()
            self.canaries.append({"prompt": prompt, "expected_prefix": prefix, "ids": ids})

    # ------------------------------------------------------------------ flow
    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.log.counters["requests"] += 1
        is_canary = False
        expected_prefix = None
        messages = body.get("messages", [])
        if self.args.canary_probability > 0 and random.random() < self.args.canary_probability:
            canary = secrets.choice(self.canaries)
            is_canary = True
            expected_prefix = canary["expected_prefix"]
            messages = [{"role": "user", "content": canary["prompt"]}]

        client_nonce = secrets.token_hex(16)
        provider_resp = requests.post(
            f"{self.args.provider_url}/v1/chat/completions",
            json={
                "messages": messages,
                "max_tokens": body.get("max_tokens", 64),
                "pome_client_nonce": client_nonce,
            },
            timeout=300,
        )
        provider_resp.raise_for_status()
        data = provider_resp.json()
        completion = data["completion"]
        tier, reason, coverage = self._verify_and_judge(
            data,
            messages,
            completion,
            expected_prefix,
            is_canary,
            body.get("max_tokens", 64),
            client_nonce,
        )
        if is_canary:
            self.log.counters["canaries"] += 1
            if tier == Tier.REJECTED:
                self.log.counters["canary_failed"] += 1

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        entry = {
            "claim": getattr(self, "_last_claim", {}),
            "canary": is_canary,
            "tier": str(tier),
            "reason": reason,
            "coverage": coverage,
            "latency_ms": latency_ms,
        }
        self.log.entries = (self.log.entries + [entry])[-200:]
        key = {Tier.VERIFIED_SOFT: "verified_soft", Tier.REJECTED: "rejected"}.get(tier, "degraded")
        self.log.counters[key] += 1

        completion["pome_verification"] = {
            "tier": str(tier),
            "reason": reason,
            "coverage": coverage,
            "canary": is_canary,
            "claim": entry["claim"],
            "claimed_model": entry["claim"].get("claimed_model", "?"),
            "served_model": entry["claim"].get("served_model", "?"),
            "latency_ms": latency_ms,
            # receipt material: everything a client needs to attest this
            # verdict to the PoME registry (path-2 flow)
            **self._receipt_material,
        }
        return completion

    def _verify_and_judge(
        self,
        data: dict[str, Any],
        messages: list[dict[str, Any]],
        completion: dict[str, Any],
        expected_prefix: list[int] | None,
        is_canary: bool,
        max_tokens: int,
        client_nonce: str,
    ) -> tuple[Tier, str, str]:
        import hashlib

        choice = completion["choices"][0]
        generated = choice.get("token_ids") or []
        content = choice["message"]["content"]
        self._receipt_material = {
            "response_hash": hashlib.sha256(content.encode()).hexdigest(),
        }
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
        if decoded.strip() != content.strip():
            return (
                Tier.REJECTED,
                "content/token mismatch (post-hoc substitution of the response)",
                "",
            )
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(text)
        claim = {"claimed_model": self.args.model, "served_model": data.get("served_model", "?")}
        self._last_claim = claim

        if is_canary and expected_prefix is not None:
            actual = generated[: len(expected_prefix)]
            if actual != expected_prefix:
                return (
                    Tier.REJECTED,
                    f"canary quality mismatch: expected prefix {expected_prefix}, got {actual}",
                    "n/a",
                )

        env_data = data.get("envelope")
        if not env_data:
            return Tier.DEGRADED, "no envelope (capture attribution missing)", ""
        try:
            envelope = ResponseEnvelope.from_json(env_data["envelope"])
            manifest = ModelManifest.from_jws(env_data["manifest_jws"])
        except Exception as exc:  # noqa: BLE001 — malformed input must fail closed
            return Tier.REJECTED, f"malformed envelope/manifest: {str(exc)[:80]}", ""
        self._receipt_material["manifest_ref"] = manifest.digest()
        if envelope.client_nonce != client_nonce:
            return Tier.REJECTED, "client nonce mismatch (replay or provider-forged envelope)", ""
        expected_digest = request_digest(prompt_ids, {"temperature": 0.0, "max_tokens": max_tokens})
        self._receipt_material["request_hash"] = expected_digest
        if envelope.request_digest != expected_digest:
            return Tier.REJECTED, "request digest mismatch (response not for this request)", ""
        rows = self.reference_rows(prompt_ids, generated)
        verifier = Verifier(
            registry=DictManifestRegistry({manifest.digest(): manifest}),
            policy=Policy(required_proof_ratio=1.0),
        )
        try:
            verdict = verifier.verify(envelope, expected_digest, RowsRef(rows), self.engine)
        except ValueError as exc:
            return Tier.REJECTED, f"shape/structure mismatch: {exc}", ""
        tier = verdict.tier
        if tier == Tier.VERIFIED_SOFT and envelope.attestation and self.attestation_backend:
            from pome.attestation import parse_attestation

            try:
                if self.attestation_backend.verify(parse_attestation(envelope.attestation)):
                    tier = Tier.VERIFIED_FULL
            except Exception:  # noqa: BLE001
                pass
        return tier, verdict.reason, verdict.coverage


def build_app(args: argparse.Namespace) -> FastAPI:
    client = Client(args)
    app = FastAPI(title="PoME verifier (client)")

    @app.post("/v1/chat/completions")
    def chat(body: dict[str, Any]) -> JSONResponse:
        return JSONResponse(client.chat(body))

    @app.get("/trust/state")
    def trust_state() -> dict[str, Any]:
        return {"counters": client.log.counters, "entries": client.log.entries[-50:]}

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return (UPLOAD_DIR / "static" / "index.html").read_text()

    app.mount("/static", StaticFiles(directory=UPLOAD_DIR / "static"), name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--provider-url", default="http://127.0.0.1:8090")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--canary-probability", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--proof-engine", choices=["naive", "toploc"], default="toploc")
    parser.add_argument(
        "--attestation-backend",
        default=None,
        help="Tier FULL: trusted digest prefix for attestation evidence (demo backend)",
    )
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(build_app(args), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
