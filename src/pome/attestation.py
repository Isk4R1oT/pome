"""Tier FULL attestation interface: envelope attestation block + verification backend.

NOTE: Hardware NRAS + CPU TEE (TDX/SNP) verification backend integration is
planned (requires H100+ Confidential Computing hardware). This module defines
the stable envelope block format and verification protocol, bound to
`envelope.chain_head` to prevent cross-envelope attestation replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from pome.canonical import digest_json


@dataclass(frozen=True)
class AttestationBlock:
    nras_token: str
    tee_measurement: str
    evidence: str
    bound_chain_head: str = ""

    def digest(self) -> str:
        return digest_json(
            {
                "nras_token": self.nras_token,
                "tee_measurement": self.tee_measurement,
                "evidence_digest": digest_json({"evidence": self.evidence}),
                "bound_chain_head": self.bound_chain_head,
            }
        )


class AttestationBackend(Protocol):
    """Verifies hardware evidence. Production: nvtrust + CPU TEE verification."""

    def verify(self, block: AttestationBlock, *, expected_chain_head: str = "") -> bool: ...


@dataclass(frozen=True)
class StaticKeyBackend:
    """Test-only backend: accepts blocks whose digest matches a known prefix.

    NOT for production use. Replace with an NRAS + TDX/SNP backend.
    """

    trusted_prefix: str

    def verify(self, block: AttestationBlock, *, expected_chain_head: str = "") -> bool:
        if expected_chain_head and block.bound_chain_head != expected_chain_head:
            return False
        return block.digest().startswith(self.trusted_prefix)


def parse_attestation(raw: dict[str, Any]) -> AttestationBlock:
    return AttestationBlock(
        nras_token=str(raw["nras_token"]),
        tee_measurement=str(raw["tee_measurement"]),
        evidence=str(raw["evidence"]),
        bound_chain_head=str(raw.get("bound_chain_head", "")),
    )
