"""Deterministic canonicalization and hashing primitives.

Every digest in the protocol is sha256 over canonical bytes:
JSON with sorted keys, no whitespace, UTF-8.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

Json = dict[str, Any]


def canonical_json_bytes(obj: Json) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_json(obj: Json) -> str:
    return sha256_hex(canonical_json_bytes(obj))
