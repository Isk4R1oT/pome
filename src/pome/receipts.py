"""PoME receipts: signed statements that a verification verdict happened.

A receipt binds {manifest, request hash, response hash, tier, timestamp,
operator} and is signed by the PoME service key. It is the monetizable
artifact: an auditor, regulator or counterparty can verify it offline with
the service public key — without seeing any content. The service never
learns prompts or responses: only digests cross the wire.

Signing key: from POME_SERVICE_KEY (hex, 32 bytes) in production; ephemeral
in tests. Public key published at /.well-known/pome.json.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes, sha256_hex

RECEIPT_VERSION = "0.1"


@dataclass(frozen=True)
class Receipt:
    receipt_id: str
    issued_at: str
    manifest_ref: str
    request_hash: str
    response_hash: str
    tier: str
    coverage: str
    operator: str
    service_key_id: str
    signature: str

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "pome_receipt_version": RECEIPT_VERSION,
            "receipt_id": self.receipt_id,
            "issued_at": self.issued_at,
            "manifest_ref": self.manifest_ref,
            "request_hash": self.request_hash,
            "response_hash": self.response_hash,
            "tier": self.tier,
            "coverage": self.coverage,
            "operator": self.operator,
            "service_key_id": self.service_key_id,
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.unsigned_dict()
        d["signature"] = self.signature
        return d


def _key_id(public_key: Ed25519PublicKey) -> str:
    return sha256_hex(public_key.public_bytes_raw())[:16]


@dataclass
class ReceiptSigner:
    """Service-side signer. One per deployment; key from env in prod."""

    private_key: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate)
    _counter: int = 0

    @classmethod
    def from_env(cls, env_var: str = "POME_SERVICE_KEY") -> ReceiptSigner:
        """Persistent identity: the hex-encoded 32-byte key from the environment.
        Without it every restart silently invalidates all previously issued
        receipts — the registry forgets who it was."""
        import os

        raw = os.environ.get(env_var)
        if raw:
            return cls(private_key=Ed25519PrivateKey.from_private_bytes(bytes.fromhex(raw)))
        return cls()

    @property
    def public_key(self) -> Ed25519PublicKey:
        return self.private_key.public_key()

    @property
    def key_id(self) -> str:
        return _key_id(self.public_key)

    def issue(
        self,
        manifest_ref: str,
        request_hash: str,
        response_hash: str,
        tier: str,
        coverage: str,
        operator: str,
    ) -> Receipt:
        self._counter += 1
        issued_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rid = sha256_hex(
            f"{self.key_id}:{issued_at}:{self._counter}:{request_hash}".encode()
        )[:24]
        unsigned = Receipt(
            receipt_id=rid,
            issued_at=issued_at,
            manifest_ref=manifest_ref,
            request_hash=request_hash,
            response_hash=response_hash,
            tier=tier,
            coverage=coverage,
            operator=operator,
            service_key_id=self.key_id,
            signature="",
        )
        sig = self.private_key.sign(canonical_json_bytes(unsigned.unsigned_dict()))
        import base64

        return Receipt(
            **{**unsigned.__dict__, "signature": base64.urlsafe_b64encode(sig).decode().rstrip("=")}
        )


def receipt_from_dict(data: dict[str, Any]) -> Receipt:
    keys = {
        "receipt_id",
        "issued_at",
        "manifest_ref",
        "request_hash",
        "response_hash",
        "tier",
        "coverage",
        "operator",
        "service_key_id",
        "signature",
    }
    return Receipt(**{k: v for k, v in data.items() if k in keys})


def verify_receipt(receipt: Receipt, public_key: Ed25519PublicKey) -> bool:
    import base64

    sig = base64.urlsafe_b64decode(receipt.signature + "=" * (-len(receipt.signature) % 4))
    try:
        public_key.verify(sig, canonical_json_bytes(receipt.unsigned_dict()))
    except InvalidSignature:
        return False
    return receipt.service_key_id == _key_id(public_key)
