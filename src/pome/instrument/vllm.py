"""vLLM adapter: thin wiring of ProofCapture into a vLLM serving process.

Not runnable without a GPU + vLLM install; kept in-repo so the integration
contract is reviewable and the GPU phase starts from code, not from scratch.

Integration points (vLLM 0.32-era layout):
- offline/embedding path: wrap the model before `LLM.generate`, feed hidden
  rows to the capture from the same hook used by toploc-experiments;
- serving path (OpenAI server): a custom `LogitsProcessor`-adjacent hook is
  NOT sufficient — proofs need last hidden states, so the integration point
  is the model wrapper (same as offline). The OpenAI-facing envelope assembly
  happens in the serving wrapper around each request.
"""

from __future__ import annotations

from typing import Any

from pome.envelope import ResponseEnvelope, request_digest
from pome.instrument.base import ProofCapture
from pome.manifest import ModelManifest


class VLLMProofWrapper:
    """Holds capture state for one engine instance and assembles envelopes."""

    def __init__(self, capture: ProofCapture, manifest: ModelManifest) -> None:
        self._capture = capture
        self._manifest_ref = manifest.digest()

    def build_envelope(
        self,
        prompt_token_ids: list[int],
        sampling_params: dict[str, Any],
        nonce: str,
        engine_version: str,
        gpu: str,
    ) -> ResponseEnvelope:
        chunks = self._capture.finalize()
        return ResponseEnvelope.assemble(
            manifest_ref=self._manifest_ref,
            request_digest=request_digest(prompt_token_ids, sampling_params),
            chunks=chunks,
            nonce=nonce,
            engine_name="vllm",
            engine_version=engine_version,
            engine_gpu=gpu,
            issued_at=_utc_now(),
        )


def _utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
