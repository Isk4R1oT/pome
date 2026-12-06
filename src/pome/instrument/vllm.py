"""Offline/eager vLLM wrapper wiring `ProofCapture` to `ResponseEnvelope`.

For high-throughput serving under CUDA graphs and continuous batching, use
`pome.instrument.vllm_plugin` (activated via `POME_ENABLE=1`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pome.envelope import ResponseEnvelope, request_digest
from pome.instrument.base import ProofCapture
from pome.manifest import ModelManifest


class VLLMProofWrapper:
    """Holds capture state for one eager engine instance and assembles envelopes."""

    def __init__(self, capture: ProofCapture, manifest: ModelManifest) -> None:
        self._capture = capture
        self._manifest_ref = manifest.digest()

    def build_envelope(
        self,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
        sampling_params: dict[str, Any],
        nonce: str,
        engine_version: str,
        gpu: str,
        *,
        client_nonce: str = "",
        prev_ref: str = "",
    ) -> ResponseEnvelope:
        rows = self._capture.take_rows()
        chunks = self._capture.build_chunks(rows, generated_token_ids)
        return ResponseEnvelope.assemble(
            manifest_ref=self._manifest_ref,
            request_digest=request_digest(prompt_token_ids, sampling_params),
            chunks=chunks,
            nonce=nonce,
            engine_name="vllm",
            engine_version=engine_version,
            engine_gpu=gpu,
            issued_at=_utc_now(),
            client_nonce=client_nonce,
            prev_ref=prev_ref,
        )


def _utc_now() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
