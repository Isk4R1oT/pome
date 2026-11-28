"""Tier FULL attestation: envelope attestation block + verification backend.

The envelope carries an optional attestation block produced inside a
hardware TEE (NVIDIA CC + CPU TEE). The verifier upgrades VERIFIED-SOFT to
VERIFIED-FULL only when the block verifies against a trusted backend
(NRAS + CPU TEE evidence). The backend is injected: production uses nvtrust
plus the CPU TEE verification library; tests use a fake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pome.canonical import digest_json


@dataclass(frozen=True)
class AttestationBlock:
    nras_token: str
    tee_measurement: str
    evidence: str

    def digest(self) -> str:
        return digest_json(
            {
                "nras_token": self.nras_token,
                "tee_measurement": self.tee_measurement,
                "evidence_digest": digest_json({"evidence": self.evidence}),
            }
        )


class AttestationBackend(Protocol):
    """Verifies hardware evidence. Production: nvtrust + TEE verification."""

    def verify(self, block: AttestationBlock) -> bool: ...


@dataclass(frozen=True)
class StaticKeyBackend:
    """Test/demo backend: accepts blocks signed with a known digest prefix."""

    trusted_prefix: str

    def verify(self, block: AttestationBlock) -> bool:
        return block.digest().startswith(self.trusted_prefix)


def parse_attestation(raw: dict) -> AttestationBlock:
    return AttestationBlock(
        nras_token=str(raw["nras_token"]),
        tee_measurement=str(raw["tee_measurement"]),
        evidence=str(raw["evidence"]),
    )
