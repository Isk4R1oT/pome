"""Manifest transparency log: append-only, hash-chained registry.

Operators register signed model manifests; clients fetch by digest and verify
the hash chain. Both `manifest_digest` AND `sha256(manifest_jws)` are covered
by `entry_hash` via canonical JSON (preventing delimiter injection and silent
DB overwrite of `manifest_jws`). Conflicting JWS submissions for an already
registered digest are rejected (first-write-wins immutability).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pome.canonical import digest_json, sha256_hex

GENESIS = sha256_hex(b"pome-transparency-genesis")


def chain_hash(
    prev: str,
    index: int,
    manifest_digest: str,
    registered_at: str,
    manifest_jws: str = "",
) -> str:
    """Single implementation of the chain rule shared by memory and SQL stores."""
    return digest_json(
        {
            "prev": prev,
            "index": index,
            "manifest_digest": manifest_digest,
            "manifest_jws_sha256": sha256_hex(manifest_jws.encode("utf-8")),
            "registered_at": registered_at,
        }
    )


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
        existing = self.lookup(manifest_digest)
        if existing is not None:
            if existing.manifest_jws == manifest_jws:
                return existing
            raise ValueError(
                f"conflicting manifest_jws already registered for digest {manifest_digest}"
            )
        prev = self._head()
        idx = len(self.entries)
        registered_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry = RegistryEntry(
            index=idx,
            manifest_digest=manifest_digest,
            manifest_jws=manifest_jws,
            registered_at=registered_at,
            prev_hash=prev,
            entry_hash=chain_hash(prev, idx, manifest_digest, registered_at, manifest_jws),
        )
        self.entries.append(entry)
        return entry

    def lookup(self, manifest_digest: str) -> RegistryEntry | None:
        for entry in self.entries:
            if entry.manifest_digest == manifest_digest:
                return entry
        return None

    def verify_chain(self) -> bool:
        prev = GENESIS
        for entry in self.entries:
            expected = chain_hash(
                prev,
                entry.index,
                entry.manifest_digest,
                entry.registered_at,
                entry.manifest_jws,
            )
            if entry.prev_hash != prev or entry.entry_hash != expected:
                return False
            prev = entry.entry_hash
        return True

    def head(self) -> str:
        return self._head()
