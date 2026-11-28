"""Provider-side OpenAI proxy: passthrough + envelope assembly. NO trust logic.

The dishonest-provider simulations live here (this is the operator's box):
  --evil ghost          serve a cheaper model under the claimed name
  --evil posthoc        replace response text after generation
  --evil forged-proofs  ghost-generate, then mint proofs over the ghost text
                        with the claimed model (the speculative-substitution
                        attack; detectable only by CLIENT-SIDE control tasks)

Canaries deliberately do NOT exist on this side: the verifier service owns
the control-task pool, so a dishonest provider cannot recognize and skip them.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import secrets
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from pome.envelope import ResponseEnvelope, request_digest
from pome.manifest import ModelManifest, PublisherKind
from pome.proofs.naive import NaiveCongruenceEngine


class Provider:
    def __init__(self, args: argparse.Namespace) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.args = args
        self.capture_dir = Path(args.capture_dir)
        if args.proof_engine == "toploc":
            from pome.proofs.toploc import ToplocEngine

            self.engine = ToplocEngine(chunk_size=32)
        else:
            self.engine = NaiveCongruenceEngine(chunk_size=32, top_k=args.top_k)
        self.manifest = self._build_manifest()
        self.mint_model: Any = None

    def _build_manifest(self) -> ModelManifest:
        import os
        from pathlib import Path

        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        snapshot = next(cache.glob(f"models--{self.args.model.replace('/', '--')}/snapshots/*"))
        private_key = Ed25519PrivateKey.generate()
        manifest = ModelManifest.build(
            model_dir=snapshot,
            model_id=self.args.model,
            model_revision="served",
            publisher_kind=PublisherKind.SELF,
            public_key=private_key.public_key(),
        )
        manifest.sign(private_key)
        return manifest

    def _rows(
        self, completion_id: str | None, prompt_ids: list[int], n_tokens: int
    ) -> np.ndarray | None:
        # preferred: the request-unique capture (concurrent identical prompts
        # cannot collide). vLLM's engine request id is the API id plus an
        # engine suffix ("chatcmpl-X" -> "chatcmpl-X-ab12cd34"), so match by
        # prefix; fall back to the prompt-hash capture (legacy naming).
        candidates: list[Path] = []
        if completion_id:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in completion_id)
            candidates.extend(sorted(self.capture_dir.glob(f"{safe}*.npy")))
        h = hashlib.sha256(b"".join(t.to_bytes(4, "big") for t in prompt_ids)).hexdigest()[:24]
        candidates.append(self.capture_dir / f"{h}.npy")
        for path in candidates:
            rows = self._await_rows(path, n_tokens)
            if rows is not None:
                with suppress(Exception):
                    path.unlink()  # consume: no stale reuse
                return rows
        return None

    @staticmethod
    def _await_rows(path: Path, n_tokens: int, timeout: float = 10.0) -> np.ndarray | None:
        """The capture flush is async; wait until all generated rows landed.
        Under a burst the single flush worker can lag several seconds behind
        generation — patience here is cheaper than a false DEGRADED."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if path.exists():
                with suppress(Exception):
                    rows = np.load(path)
                    if rows.shape[0] >= n_tokens:
                        return rows[:n_tokens]
            time.sleep(0.05)
        return None

    def _mint_rows(self, prompt_ids: list[int], generated: list[int]) -> np.ndarray:
        import torch
        from transformers import AutoModelForCausalLM

        if self.mint_model is None:
            self.mint_model = AutoModelForCausalLM.from_pretrained(
                self.args.model, dtype=torch.bfloat16, device_map="cuda"
            )
            self.mint_model.eval()
        rows: list = []

        def hook(_m: object, _i: object, o: object) -> None:
            hidden = o[0] if isinstance(o, tuple) else o
            rows.append(hidden[0, -1, :].detach().float().cpu().numpy())

        handle = self.mint_model.model.norm.register_forward_hook(hook)
        try:
            for i in range(len(generated)):
                with torch.no_grad():
                    self.mint_model(torch.tensor([prompt_ids + generated[:i]], device="cuda"))
        finally:
            handle.remove()
        return np.stack(rows)

    def handle(
        self, body: dict[str, Any], prompt_ids: list[int], prompt_text: str = ""
    ) -> dict[str, Any]:
        generated, content, completion, sampling = self._generate(body, prompt_text)
        if self.args.evil == "posthoc":
            content = "This response was substituted after generation by a dishonest provider."
            completion["choices"][0]["message"]["content"] = content
        rows = self._rows(completion.get("id"), prompt_ids, len(generated))
        if self.args.evil == "forged-proofs" and rows is not None:
            rows = self._mint_rows(prompt_ids, generated)
        envelope = None
        if rows is not None and len(rows) >= len(generated):
            envelope = self._assemble(
                prompt_ids, generated, rows, sampling, body.get("pome_client_nonce", "")
            )
        return {"completion": completion, "envelope": envelope, "served_model": self.args.model}

    def _generate(
        self, body: dict[str, Any], prompt_text: str
    ) -> tuple[list[int], str, dict[str, Any], dict[str, Any]]:
        sampling: dict[str, Any] = {"temperature": 0.0, "max_tokens": body.get("max_tokens", 64)}
        if self.args.engine == "sglang":
            # the OpenAI-compatible endpoint does not return token ids, so the
            # SGLang lane uses the native /generate (output_ids are exact)
            sp: dict[str, Any] = {
                "temperature": sampling["temperature"],
                "max_new_tokens": sampling["max_tokens"],
            }
            if body.get("ignore_eos"):
                sp["ignore_eos"] = True
                sp["min_new_tokens"] = sampling["max_tokens"]
            upstream = requests.post(
                f"{self.args.vllm_url}/generate",
                json={"text": prompt_text, "sampling_params": sp},
                timeout=300,
            )
            upstream.raise_for_status()
            data = upstream.json()
            content = data["text"]
            generated = data.get("output_ids") or []
            completion = {
                "id": (data.get("meta_info") or {}).get("id", ""),
                "choices": [{"message": {"content": content}, "token_ids": generated}],
            }
            return generated, content, completion, sampling
        upstream_body: dict[str, Any] = {
            "model": body.get("model") or self.args.model,
            "messages": body.get("messages", []),
            **sampling,
            "return_token_ids": True,
        }
        if body.get("ignore_eos"):
            upstream_body["ignore_eos"] = True
            upstream_body["min_tokens"] = sampling["max_tokens"]
        upstream = requests.post(
            f"{self.args.vllm_url}/v1/chat/completions",
            json=upstream_body,
            timeout=300,
        )
        upstream.raise_for_status()
        completion = upstream.json()
        choice = completion["choices"][0]
        return (
            choice.get("token_ids") or [],
            choice["message"]["content"],
            completion,
            sampling,
        )

    def _assemble(
        self,
        prompt_ids: list[int],
        generated: list[int],
        rows: np.ndarray,
        sampling: dict[str, Any],
        client_nonce: str,
    ) -> dict[str, Any]:
        chunks = []
        cs = self.engine.chunk_size
        for start in range(0, len(generated), cs):
            part = generated[start : start + cs]
            proof = self.engine.commit_chunk(
                rows[start : start + len(part)], np.array(part, dtype=np.int64)
            )
            chunks.append((tuple(part), proof))
        envelope = ResponseEnvelope.assemble(
            manifest_ref=self.manifest.digest(),
            request_digest=request_digest(prompt_ids, sampling),
            chunks=chunks,
            nonce=secrets.token_hex(16),
            engine_name="vllm-pome",
            engine_version="0.2",
            engine_gpu="provider",
            issued_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            client_nonce=client_nonce,
        )
        return {
            "envelope": envelope.to_json(),
            "manifest_jws": self.manifest.signed_jws(),
        }


def build_app(args: argparse.Namespace) -> FastAPI:
    provider = Provider(args)
    app = FastAPI(title="PoME provider (dishonest-capable)")

    @app.post("/v1/chat/completions")
    def chat(body: dict[str, Any]) -> JSONResponse:
        text = provider.tokenizer.apply_chat_template(
            body.get("messages", []), tokenize=False, add_generation_prompt=True
        )
        prompt_ids = provider.tokenizer.encode(text)
        return JSONResponse(provider.handle(body, prompt_ids, text))

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="claimed model")
    parser.add_argument(
        "--evil", choices=["none", "ghost", "posthoc", "forged-proofs"], default="none"
    )
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--capture-dir", default="/tmp/pome_capture")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--proof-engine", choices=["naive", "toploc"], default="toploc")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(build_app(args), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
