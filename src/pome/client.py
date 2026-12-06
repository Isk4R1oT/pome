"""Client SDK for PoME Cloud: receipts, registry, signed pools.

Production deployments MUST pass `pinned_public_key` (instead of relying on
TOFU over `/.well-known/pome.json`) and use HTTPS.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from pome.manifest import ModelManifest
from pome.pool import CanaryPool, verify_pool
from pome.receipts import Receipt, receipt_from_dict, verify_receipt


class CloudClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: int = 30,
        *,
        pinned_public_key: Ed25519PublicKey | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._public_key: Ed25519PublicKey | None = pinned_public_key

    # ------------------------------------------------------------- plumbing
    def _get(self, path: str) -> bytes:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=self.timeout) as r:
            return bytes(r.read())

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-PoME-Key"] = self.api_key
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            parsed: dict[str, Any] = json.loads(r.read())
            return parsed

    # ------------------------------------------------------------------ keys
    @property
    def public_key(self) -> Ed25519PublicKey:
        if self._public_key is None:
            data = json.loads(self._get("/.well-known/pome.json"))
            b64 = str(data["public_key"])
            raw = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4))
            self._public_key = Ed25519PublicKey.from_public_bytes(raw)
        return self._public_key

    def create_key(self, operator: str) -> str:
        """Register an operator account; the key is stored on this client."""
        data = self._post("/keys", {"operator": operator})
        self.api_key = str(data["api_key"])
        return self.api_key

    # --------------------------------------------------------------- receipts
    def issue_receipt(
        self,
        manifest_ref: str,
        request_hash: str,
        response_hash: str,
        tier: str,
        operator: str,
        coverage: str = "",
    ) -> Receipt:
        data = self._post(
            "/receipt",
            {
                "manifest_ref": manifest_ref,
                "request_hash": request_hash,
                "response_hash": response_hash,
                "tier": tier,
                "coverage": coverage,
                "operator": operator,
            },
        )
        receipt = receipt_from_dict(data)
        if not verify_receipt(receipt, self.public_key):
            raise ReceiptError("receipt signature invalid")
        return receipt

    def fetch_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        """Public lookup by receipt id — verified locally against service public key."""
        try:
            data: dict[str, Any] = json.loads(self._get(f"/r/{receipt_id}"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        receipt = receipt_from_dict(data)
        if not verify_receipt(receipt, self.public_key):
            raise ReceiptError("fetched receipt signature failed local verification")
        data["signature_valid"] = True
        return data

    # --------------------------------------------------------------- registry
    def register_manifest(self, manifest_digest: str, manifest_jws: str) -> dict[str, Any]:
        return self._post(
            "/manifests", {"manifest_digest": manifest_digest, "manifest_jws": manifest_jws}
        )

    def fetch_manifest(self, manifest_digest: str) -> dict[str, Any] | None:
        try:
            data: dict[str, Any] = json.loads(self._get(f"/manifests/{manifest_digest}"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        jws = data.get("manifest_jws")
        if not isinstance(jws, str):
            raise ReceiptError("registry response missing manifest_jws")
        manifest = ModelManifest.from_jws(jws)
        if manifest.digest() != manifest_digest:
            raise ReceiptError(
                f"registry returned manifest digest {manifest.digest()} "
                f"!= requested {manifest_digest}"
            )
        return data

    # ------------------------------------------------------------------ pools
    def fetch_pool(self) -> CanaryPool:
        pool = CanaryPool.from_json(self._get("/pool").decode("utf-8"))
        if not verify_pool(pool, self.public_key):
            raise ReceiptError("pool signature invalid")
        return pool

    # ----------------------------------------------------------------- rating
    def fetch_rating(self) -> list[dict[str, Any]]:
        """Public honesty leaderboard — no key required."""
        data: list[dict[str, Any]] = json.loads(self._get("/rating"))
        return data


class ReceiptError(Exception):
    """Raised when a cloud artifact fails verification."""
