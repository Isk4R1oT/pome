"""PoME receipts: signed statements that a verification verdict happened.

A receipt binds {manifest, request hash, response hash, tier, timestamp,
operator, attester} and is signed by the PoME service key with explicit
domain separation (`pome-receipt-v0.1:`). An auditor or counterparty can
verify it offline with the service public key without seeing any prompts
or responses.
"""

from __future__ import annotations

import base64
import binascii
import os
import secrets
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes, sha256_hex

RECEIPT_VERSION = "0.1"
_RECEIPT_DOMAIN = b"pome-receipt-v0.1:"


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
    attester: str = ""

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
            "attester": self.attester,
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

    @classmethod
    def from_env(
        cls, env_var: str = "POME_SERVICE_KEY", *, require: bool = False
    ) -> ReceiptSigner:
        """Load persistent hex-encoded 32-byte Ed25519 key from environment."""
        raw = os.environ.get(env_var)
        if raw:
            return cls(private_key=Ed25519PrivateKey.from_private_bytes(bytes.fromhex(raw)))
        if require:
            raise RuntimeError(f"required signing key env var {env_var} is not set")
        warnings.warn(
            f"{env_var} is unset; generating ephemeral Ed25519 key "
            "(all receipts invalidated on restart)",
            RuntimeWarning,
            stacklevel=2,
        )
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
        attester: str = "",
    ) -> Receipt:
        issued_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entropy = secrets.token_hex(12)
        rid = sha256_hex(
            f"{self.key_id}:{issued_at}:{entropy}:{request_hash}".encode()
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
            attester=attester,
            service_key_id=self.key_id,
            signature="",
        )
        sig = self.private_key.sign(
            _RECEIPT_DOMAIN + canonical_json_bytes(unsigned.unsigned_dict())
        )
        return Receipt(
            **{
                **unsigned.__dict__,
                "signature": base64.urlsafe_b64encode(sig).decode("ascii").rstrip("="),
            }
        )


def receipt_from_dict(data: dict[str, Any]) -> Receipt:
    version = data.get("pome_receipt_version")
    if version is not None and version != RECEIPT_VERSION:
        raise ValueError(f"unsupported receipt version: {version}")
    return Receipt(
        receipt_id=str(data["receipt_id"]),
        issued_at=str(data["issued_at"]),
        manifest_ref=str(data["manifest_ref"]),
        request_hash=str(data["request_hash"]),
        response_hash=str(data["response_hash"]),
        tier=str(data["tier"]),
        coverage=str(data["coverage"]),
        operator=str(data["operator"]),
        attester=str(data.get("attester", "")),
        service_key_id=str(data["service_key_id"]),
        signature=str(data["signature"]),
    )


def verify_receipt(receipt: Receipt, public_key: Ed25519PublicKey) -> bool:
    if receipt.service_key_id != _key_id(public_key):
        return False
    try:
        sig = base64.urlsafe_b64decode(
            receipt.signature + "=" * (-len(receipt.signature) % 4)
        )
        public_key.verify(
            sig, _RECEIPT_DOMAIN + canonical_json_bytes(receipt.unsigned_dict())
        )
    except (InvalidSignature, ValueError, binascii.Error):
        return False
    return True
