"""Signed canary pools: closed content, open mechanism.

The pool FILE is signed by the PoME service key; clients verify the signature
before trusting canaries. Content rotates by version. In production the
actual prompts/expected prefixes are the one real secret of the system
(operators must not recognize control tasks); this module is the mechanism,
not the secret.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes


@dataclass(frozen=True)
class CanaryPool:
    pool_id: str
    version: int
    created_at: str
    canaries: tuple[dict[str, Any], ...]
    signature: str

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "pome_pool_version": "0.1",
            "pool_id": self.pool_id,
            "version": self.version,
            "created_at": self.created_at,
            "canaries": list(self.canaries),
        }

    def to_json(self) -> str:
        d = self.unsigned_dict()
        d["signature"] = self.signature
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> CanaryPool:
        d = json.loads(raw)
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
        import time

        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        unsigned = CanaryPool(
            pool_id=pool_id,
            version=version,
            created_at=created,
            canaries=tuple(canaries),
            signature="",
        )
        sig = self.private_key.sign(canonical_json_bytes(unsigned.unsigned_dict()))
        return CanaryPool(
            **{
                **unsigned.__dict__,
                "signature": base64.urlsafe_b64encode(sig).decode().rstrip("="),
            }
        )


def verify_pool(pool: CanaryPool, public_key: Ed25519PublicKey) -> bool:
    sig = base64.urlsafe_b64decode(pool.signature + "=" * (-len(pool.signature) % 4))
    try:
        public_key.verify(sig, canonical_json_bytes(pool.unsigned_dict()))
    except InvalidSignature:
        return False
    return True
