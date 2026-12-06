"""Deterministic canonicalization and hashing primitives.

Every digest in the protocol is SHA-256 over canonical UTF-8 JSON bytes:
sorted keys, no whitespace, NaN/Infinity forbidden, -0.0 normalized to 0.0.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

Json = dict[str, Any]


def _normalize(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float not allowed in canonical JSON: {obj!r}")
        if obj == 0.0:
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    return obj


def canonical_json_str(obj: Json) -> str:
    return json.dumps(
        _normalize(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(obj: Json) -> bytes:
    return canonical_json_str(obj).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_json(obj: Json) -> str:
    return sha256_hex(canonical_json_bytes(obj))
