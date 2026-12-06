"""Signed canary pools: closed content, open mechanism.

The pool file is signed by the PoME service key with explicit domain separation
(`pome-pool-v0.1:`); clients verify the signature before trusting canaries.
"""

from __future__ import annotations

import base64
import binascii
import json
import time
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes, canonical_json_str

POOL_VERSION = "0.1"
_POOL_DOMAIN = b"pome-pool-v0.1:"


@dataclass(frozen=True)
class CanaryPool:
    pool_id: str
    version: int
    created_at: str
    canaries: tuple[dict[str, Any], ...]
    signature: str

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "pome_pool_version": POOL_VERSION,
            "pool_id": self.pool_id,
            "version": self.version,
            "created_at": self.created_at,
            "canaries": list(self.canaries),
        }

    def to_json(self) -> str:
        d = self.unsigned_dict()
        d["signature"] = self.signature
        return canonical_json_str(d)

    @classmethod
    def from_json(cls, raw: str) -> CanaryPool:
        d = json.loads(raw)
        version = d.get("pome_pool_version")
        if version != POOL_VERSION:
            raise ValueError(f"unsupported pool version: {version}")
        return cls(
            pool_id=str(d["pool_id"]),
            version=int(d["version"]),
            created_at=str(d["created_at"]),
            canaries=tuple(d["canaries"]),
            signature=str(d["signature"]),
        )


@dataclass
class PoolSigner:
    private_key: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate)

    def sign(self, pool_id: str, version: int, canaries: list[dict[str, Any]]) -> CanaryPool:
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        unsigned = CanaryPool(
            pool_id=pool_id,
            version=version,
            created_at=created,
            canaries=tuple(canaries),
            signature="",
        )
        sig = self.private_key.sign(
            _POOL_DOMAIN + canonical_json_bytes(unsigned.unsigned_dict())
        )
        return CanaryPool(
            **{
                **unsigned.__dict__,
                "signature": base64.urlsafe_b64encode(sig).decode("ascii").rstrip("="),
            }
        )


def verify_pool(pool: CanaryPool, public_key: Ed25519PublicKey) -> bool:
    try:
        sig = base64.urlsafe_b64decode(pool.signature + "=" * (-len(pool.signature) % 4))
        public_key.verify(sig, _POOL_DOMAIN + canonical_json_bytes(pool.unsigned_dict()))
    except (InvalidSignature, ValueError, binascii.Error):
        return False
    return True
