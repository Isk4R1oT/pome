"""Agent trajectory chaining: bind a sequence of inference calls into one
attested chain. Each call's envelope references the previous call's
chain_head; tampering with any intermediate step (tool result, message,
sub-call output) breaks every subsequent link.

Usage: the client passes `prev_ref` (the previous envelope's chain_head) with
the next request; the provider assembles envelopes with `prev_ref` set; the
verifier checks the chain after verifying each envelope.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pome.envelope import ResponseEnvelope

GENESIS = "pome-trajectory-genesis"


@dataclass(frozen=True)
class TrajectoryLink:
    """One verified step of an agent trajectory."""

    chain_head: str
    request_digest: str
    transcript_head: str


@dataclass
class Trajectory:
    """Client-side trajectory verifier: follows the envelope chain."""

    links: list[TrajectoryLink] = field(default_factory=list)

    def expected_prev(self) -> str:
        return self.links[-1].chain_head if self.links else GENESIS

    def append(self, envelope: ResponseEnvelope) -> TrajectoryLink:
        if envelope.prev_ref != self.expected_prev():
            raise TrajectoryError(
                f"broken chain: expected prev {self.expected_prev()[:16]}, "
                f"got {envelope.prev_ref[:16]}"
            )
        link = TrajectoryLink(
            chain_head=envelope.chain_head,
            request_digest=envelope.request_digest,
            transcript_head=envelope.chain_head,
        )
        self.links.append(link)
        return link


class TrajectoryError(Exception):
    """Raised when an agent trajectory chain does not link up."""
