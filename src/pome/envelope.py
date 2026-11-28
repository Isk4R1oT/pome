"""Response envelope: a verifiable container for one inference result.

The envelope carries the generated tokens split into proof chunks, a hash
chain over those chunks (truncation/reorder detection), a request digest
binding, and a client nonce (replay detection). The server may hint at its
trust tier, but the verifier derives the tier itself and never trusts the hint.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

from pome.canonical import digest_json, sha256_hex

ENVELOPE_VERSION = "0.1"
GENESIS_LABEL = "pome-genesis"


@dataclass(frozen=True)
class EnvelopeChunk:
    index: int
    token_ids: tuple[int, ...]
    proof: bytes
    prev_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "token_count": len(self.token_ids),
            "tokens": _b64(_encode_tokens(self.token_ids)),
            "proof": _b64(self.proof),
            "prev": self.prev_digest,
        }

    def canonical_digest(self) -> str:
        return digest_json(self.to_dict())


@dataclass(frozen=True)
class ResponseEnvelope:
    manifest_ref: str
    request_digest: str
    chunks: tuple[EnvelopeChunk, ...]
    issued_at: str
    nonce: str
    tier_hint: str
    engine_name: str
    engine_version: str
    engine_gpu: str
    client_nonce: str = ""
    prev_ref: str = ""  # previous envelope chain_head in an agent trajectory
    attestation: dict | None = None  # Tier FULL evidence (parsed by verifier)

    # ------------------------------------------------------------------ build
    @classmethod
    def assemble(
        cls,
        manifest_ref: str,
        request_digest: str,
        chunks: list[tuple[tuple[int, ...], bytes]],
        nonce: str,
        engine_name: str,
        engine_version: str,
        engine_gpu: str,
        issued_at: str,
        tier_hint: str = "SOFT",
        client_nonce: str = "",
        prev_ref: str = "",
    ) -> ResponseEnvelope:
        genesis = sha256_hex(f"{GENESIS_LABEL}:{manifest_ref}:{request_digest}".encode())
        built: list[EnvelopeChunk] = []
        prev = genesis
        for index, (token_ids, proof) in enumerate(chunks):
            chunk = EnvelopeChunk(
                index=index, token_ids=tuple(token_ids), proof=proof, prev_digest=prev
            )
            built.append(chunk)
            prev = chunk.canonical_digest()
        return cls(
            manifest_ref=manifest_ref,
            request_digest=request_digest,
            chunks=tuple(built),
            issued_at=issued_at,
            nonce=nonce,
            tier_hint=tier_hint,
            engine_name=engine_name,
            engine_version=engine_version,
            engine_gpu=engine_gpu,
            client_nonce=client_nonce,
            prev_ref=prev_ref,
        )

    @property
    def chain_head(self) -> str:
        return self.chunks[-1].canonical_digest()

    # ----------------------------------------------------------------- encode
    def to_dict(self) -> dict[str, Any]:
        return {
            "pome_envelope_version": ENVELOPE_VERSION,
            "manifest_ref": self.manifest_ref,
            "request_digest": self.request_digest,
            "tier_hint": self.tier_hint,
            "engine": {
                "name": self.engine_name,
                "version": self.engine_version,
                "gpu": self.engine_gpu,
            },
            "issued_at": self.issued_at,
            "nonce": self.nonce,
            "client_nonce": self.client_nonce,
            "prev_ref": self.prev_ref,
            "attestation": self.attestation,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> ResponseEnvelope:
        data = json.loads(raw)
        if data["pome_envelope_version"] != ENVELOPE_VERSION:
            raise ValueError(f"unsupported envelope version: {data['pome_envelope_version']}")
        chunks = tuple(
            EnvelopeChunk(
                index=int(c["index"]),
                token_ids=tuple(_decode_tokens(_b64decode(c["tokens"]))),
                proof=_b64decode(c["proof"]),
                prev_digest=str(c["prev"]),
            )
            for c in data["chunks"]
        )
        return cls(
            manifest_ref=str(data["manifest_ref"]),
            request_digest=str(data["request_digest"]),
            chunks=chunks,
            issued_at=str(data["issued_at"]),
            nonce=str(data["nonce"]),
            tier_hint=str(data["tier_hint"]),
            engine_name=str(data["engine"]["name"]),
            engine_version=str(data["engine"]["version"]),
            engine_gpu=str(data["engine"]["gpu"]),
            client_nonce=str(data.get("client_nonce", "")),
            prev_ref=str(data.get("prev_ref", "")),
            attestation=data.get("attestation"),
        )

    # ------------------------------------------------------------------ checks
    def verify_chain(self) -> bool:
        genesis = sha256_hex(f"{GENESIS_LABEL}:{self.manifest_ref}:{self.request_digest}".encode())
        prev = genesis
        for expected_index, chunk in enumerate(self.chunks):
            if chunk.index != expected_index or chunk.prev_digest != prev:
                return False
            prev = chunk.canonical_digest()
        return True


def request_digest(prompt_token_ids: list[int], sampling_params: dict[str, Any]) -> str:
    """Digest of the exact model input: token ids + sampling parameters."""
    return digest_json({"prompt_token_ids": prompt_token_ids, "sampling_params": sampling_params})


# --------------------------------------------------------------------- helpers
def _encode_tokens(token_ids: tuple[int, ...]) -> bytes:
    out = bytearray()
    for tid in token_ids:
        out.extend(tid.to_bytes(4, "big"))
    return bytes(out)


def _decode_tokens(raw: bytes) -> list[int]:
    if len(raw) % 4 != 0:
        raise ValueError("token blob length must be a multiple of 4")
    return [int.from_bytes(raw[i : i + 4], "big") for i in range(0, len(raw), 4)]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64decode(data: str) -> bytes:
    return base64.b64decode(data)
