"""Response envelope: a verifiable container for one inference result.

The envelope carries the generated tokens split into proof chunks, a hash
chain over those chunks (truncation/reorder detection) rooted in a structured
genesis digest covering all envelope metadata (manifest, request digest,
issued_at, nonce, client_nonce, prev_ref, engine, attestation), and an optional
provider Ed25519 signature over the complete envelope.

The server may hint at its trust tier, but the verifier derives the tier itself
and never trusts the hint.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes, canonical_json_str, digest_json, sha256_hex

ENVELOPE_VERSION = "0.1"
GENESIS_LABEL = "pome-genesis"
_ENVELOPE_SIG_DOMAIN = b"pome-envelope-v0.1:"
_MAX_UINT32 = (1 << 32) - 1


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
    attestation: dict[str, Any] | None = None  # Tier FULL evidence (parsed by verifier)
    signer_key_id: str | None = None
    signature: str | None = None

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
        attestation: dict[str, Any] | None = None,
    ) -> ResponseEnvelope:
        if not chunks:
            raise ValueError("envelope must contain at least one chunk")
        genesis = _genesis_digest(
            manifest_ref=manifest_ref,
            request_digest=request_digest,
            issued_at=issued_at,
            nonce=nonce,
            client_nonce=client_nonce,
            prev_ref=prev_ref,
            tier_hint=tier_hint,
            engine_name=engine_name,
            engine_version=engine_version,
            engine_gpu=engine_gpu,
            attestation=attestation,
        )
        built: list[EnvelopeChunk] = []
        prev = genesis
        for index, (token_ids, proof) in enumerate(chunks):
            tok_tuple = tuple(int(t) for t in token_ids)
            if not tok_tuple:
                raise ValueError(f"chunk {index} must contain at least one token")
            _validate_tokens(tok_tuple)
            chunk = EnvelopeChunk(
                index=index, token_ids=tok_tuple, proof=proof, prev_digest=prev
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
            attestation=attestation,
        )

    @property
    def chain_head(self) -> str:
        if not self.chunks:
            raise ValueError("envelope has no chunks")
        return self.chunks[-1].canonical_digest()

    @property
    def all_token_ids(self) -> list[int]:
        out: list[int] = []
        for chunk in self.chunks:
            out.extend(chunk.token_ids)
        return out

    # ------------------------------------------------------------------ sign
    def unsigned_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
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
        if self.chunks:
            d["chain_head"] = self.chain_head
        if self.signer_key_id is not None:
            d["signer_key_id"] = self.signer_key_id
        return d

    def sign(self, private_key: Ed25519PrivateKey) -> None:
        key_id = _key_thumbprint(private_key.public_key())
        object.__setattr__(self, "signer_key_id", key_id)
        payload = _ENVELOPE_SIG_DOMAIN + canonical_json_bytes(self.unsigned_dict())
        sig = private_key.sign(payload)
        object.__setattr__(self, "signature", _b64url(sig))

    def verify_signature(self, public_key: Ed25519PublicKey) -> bool:
        if self.signature is None or self.signer_key_id is None:
            return False
        if self.signer_key_id != _key_thumbprint(public_key):
            return False
        payload = _ENVELOPE_SIG_DOMAIN + canonical_json_bytes(self.unsigned_dict())
        try:
            sig = _b64url_decode(self.signature)
            public_key.verify(sig, payload)
        except (InvalidSignature, ValueError, binascii.Error):
            return False
        return True

    # ----------------------------------------------------------------- encode
    def to_dict(self) -> dict[str, Any]:
        d = self.unsigned_dict()
        if self.signature is not None:
            d["signature"] = self.signature
        return d

    def to_json(self) -> str:
        return canonical_json_str(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> ResponseEnvelope:
        data = json.loads(raw)
        if data.get("pome_envelope_version") != ENVELOPE_VERSION:
            raise ValueError(
                f"unsupported envelope version: {data.get('pome_envelope_version')}"
            )
        parsed_chunks: list[EnvelopeChunk] = []
        for c in data["chunks"]:
            token_ids = tuple(_decode_tokens(_b64decode(c["tokens"])))
            if "token_count" in c and int(c["token_count"]) != len(token_ids):
                raise ValueError(
                    f"chunk {c.get('index')} token_count {c['token_count']} != {len(token_ids)}"
                )
            parsed_chunks.append(
                EnvelopeChunk(
                    index=int(c["index"]),
                    token_ids=token_ids,
                    proof=_b64decode(c["proof"]),
                    prev_digest=str(c["prev"]),
                )
            )
        env = cls(
            manifest_ref=str(data["manifest_ref"]),
            request_digest=str(data["request_digest"]),
            chunks=tuple(parsed_chunks),
            issued_at=str(data["issued_at"]),
            nonce=str(data["nonce"]),
            tier_hint=str(data["tier_hint"]),
            engine_name=str(data["engine"]["name"]),
            engine_version=str(data["engine"]["version"]),
            engine_gpu=str(data["engine"]["gpu"]),
            client_nonce=str(data.get("client_nonce", "")),
            prev_ref=str(data.get("prev_ref", "")),
            attestation=data.get("attestation"),
            signer_key_id=(
                str(data["signer_key_id"]) if data.get("signer_key_id") is not None else None
            ),
            signature=str(data["signature"]) if data.get("signature") is not None else None,
        )
        declared_head = data.get("chain_head")
        if declared_head is not None and env.chunks and str(declared_head) != env.chain_head:
            raise ValueError("envelope chain_head mismatch")
        return env

    # ------------------------------------------------------------------ checks
    def verify_chain(self) -> bool:
        if not self.chunks:
            return False
        genesis = _genesis_digest(
            manifest_ref=self.manifest_ref,
            request_digest=self.request_digest,
            issued_at=self.issued_at,
            nonce=self.nonce,
            client_nonce=self.client_nonce,
            prev_ref=self.prev_ref,
            tier_hint=self.tier_hint,
            engine_name=self.engine_name,
            engine_version=self.engine_version,
            engine_gpu=self.engine_gpu,
            attestation=self.attestation,
        )
        prev = genesis
        for expected_index, chunk in enumerate(self.chunks):
            if not chunk.token_ids:
                return False
            try:
                _validate_tokens(chunk.token_ids)
            except ValueError:
                return False
            if chunk.index != expected_index or chunk.prev_digest != prev:
                return False
            prev = chunk.canonical_digest()
        return True


def request_digest(prompt_token_ids: list[int], sampling_params: dict[str, Any]) -> str:
    """Digest of the exact model input: token ids + sampling parameters."""
    return digest_json({"prompt_token_ids": prompt_token_ids, "sampling_params": sampling_params})


# --------------------------------------------------------------------- helpers
def _genesis_digest(
    *,
    manifest_ref: str,
    request_digest: str,
    issued_at: str,
    nonce: str,
    client_nonce: str,
    prev_ref: str,
    tier_hint: str,
    engine_name: str,
    engine_version: str,
    engine_gpu: str,
    attestation: dict[str, Any] | None,
) -> str:
    return digest_json(
        {
            "label": GENESIS_LABEL,
            "version": ENVELOPE_VERSION,
            "manifest_ref": manifest_ref,
            "request_digest": request_digest,
            "issued_at": issued_at,
            "nonce": nonce,
            "client_nonce": client_nonce,
            "prev_ref": prev_ref,
            "tier_hint": tier_hint,
            "engine": {
                "name": engine_name,
                "version": engine_version,
                "gpu": engine_gpu,
            },
            "attestation": attestation,
        }
    )


def _validate_tokens(token_ids: tuple[int, ...]) -> None:
    for tid in token_ids:
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 or tid > _MAX_UINT32:
            raise ValueError(f"token_id out of uint32 range: {tid!r}")


def _encode_tokens(token_ids: tuple[int, ...]) -> bytes:
    _validate_tokens(token_ids)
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


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _key_thumbprint(public_key: Ed25519PublicKey) -> str:
    return sha256_hex(public_key.public_bytes_raw())[:16]
