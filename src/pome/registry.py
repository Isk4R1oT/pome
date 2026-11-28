"""Manifest transparency log: append-only, hash-chained registry.

Operators register signed model manifests; clients fetch by digest and can
verify the chain (no silent tampering, no reordering, no backdating without
leaving a trace). This is the trust anchor for "which manifest was public at
time T" — the question a dispute or audit asks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pome.canonical import sha256_hex

GENESIS = sha256_hex(b"pome-transparency-genesis")


def chain_hash(prev: str, index: int, manifest_digest: str, registered_at: str) -> str:
    """Single implementation of the chain rule — used by the in-memory log,
    the SQL backend and chain verification, so they can never drift apart."""
    return sha256_hex(f"{prev}:{index}:{manifest_digest}:{registered_at}".encode())


@dataclass(frozen=True)
class RegistryEntry:
    index: int
    manifest_digest: str
    manifest_jws: str
    registered_at: str
    prev_hash: str
    entry_hash: str


@dataclass
class TransparencyLog:
    """In-memory log; production backing store is an append-only DB."""

    entries: list[RegistryEntry] = field(default_factory=list)

    def _head(self) -> str:
        return self.entries[-1].entry_hash if self.entries else GENESIS

    def register(self, manifest_digest: str, manifest_jws: str) -> RegistryEntry:
        prev = self._head()
        idx = len(self.entries)
        registered_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry = RegistryEntry(
            index=idx,
            manifest_digest=manifest_digest,
            manifest_jws=manifest_jws,
            registered_at=registered_at,
            prev_hash=prev,
            entry_hash=chain_hash(prev, idx, manifest_digest, registered_at),
        )
        self.entries.append(entry)
        return entry

    def lookup(self, manifest_digest: str) -> RegistryEntry | None:
        for entry in reversed(self.entries):
            if entry.manifest_digest == manifest_digest:
                return entry
        return None

    def verify_chain(self) -> bool:
        prev = GENESIS
        for entry in self.entries:
            expected = chain_hash(prev, entry.index, entry.manifest_digest, entry.registered_at)
            if entry.prev_hash != prev or entry.entry_hash != expected:
                return False
            prev = entry.entry_hash
        return True

    def head(self) -> str:
        return self._head()
