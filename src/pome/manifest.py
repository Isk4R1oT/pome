"""Model manifest: cryptographic identity of an LLM as a set of artifacts.

A manifest binds model_id + revision to digests of every artifact that defines
model behavior: weight shards, tokenizer, config, generation config, and the
quantization / proof profile. The manifest itself is signed (Ed25519, JWS compact).

The weights Merkle root uses RFC-6962-style domain separation (0x00 leaves,
0x01 internal nodes) without odd-leaf duplication, preventing second-preimage
and trailing-duplicate malleability attacks.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from pome.canonical import canonical_json_bytes, digest_json, sha256_hex

MANIFEST_VERSION = "0.1"
_MERKLE_LEAF_PREFIX = b"\x00"
_MERKLE_NODE_PREFIX = b"\x01"


class PublisherKind(StrEnum):
    UPSTREAM = "upstream"
    SELF = "self"


@dataclass(frozen=True)
class QuantizationSpec:
    format: str
    bits: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizationSpec:
        return cls(format=str(data["format"]), bits=int(data["bits"]))

    def to_dict(self) -> dict[str, Any]:
        return {"format": self.format, "bits": self.bits}


@dataclass(frozen=True)
class ProofProfile:
    """Tolerance and proof-system parameters, signed as part of the manifest.

    Thresholds are manifest data, never code constants: the verifier rejects
    envelopes proven under a different profile and fails closed on unknown systems.
    """

    system: str
    system_version: str
    chunk_size: int
    top_k: int
    max_mismatch_ratio: float
    exp_threshold: int | None = None
    mean_threshold: float | None = None
    median_threshold: float | None = None

    @classmethod
    def default(cls) -> ProofProfile:
        return cls(
            system="pome-naive",
            system_version="0.2",
            chunk_size=32,
            top_k=8,
            max_mismatch_ratio=0.15,
        )

    @classmethod
    def toploc(
        cls,
        chunk_size: int = 32,
        top_k: int = 128,
        exp_threshold: int = 38,
        mean_threshold: float = 10.0,
        median_threshold: float = 8.0,
    ) -> ProofProfile:
        return cls(
            system="toploc",
            system_version="0.2",
            chunk_size=chunk_size,
            top_k=top_k,
            max_mismatch_ratio=0.0,
            exp_threshold=exp_threshold,
            mean_threshold=mean_threshold,
            median_threshold=median_threshold,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofProfile:
        return cls(
            system=str(data["system"]),
            system_version=str(data["system_version"]),
            chunk_size=int(data["chunk_size"]),
            top_k=int(data["top_k"]),
            max_mismatch_ratio=float(data["max_mismatch_ratio"]),
            exp_threshold=(
                int(data["exp_threshold"]) if data.get("exp_threshold") is not None else None
            ),
            mean_threshold=(
                float(data["mean_threshold"]) if data.get("mean_threshold") is not None else None
            ),
            median_threshold=(
                float(data["median_threshold"])
                if data.get("median_threshold") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "system": self.system,
            "system_version": self.system_version,
            "chunk_size": self.chunk_size,
            "top_k": self.top_k,
            "max_mismatch_ratio": self.max_mismatch_ratio,
        }
        if self.exp_threshold is not None:
            out["exp_threshold"] = self.exp_threshold
        if self.mean_threshold is not None:
            out["mean_threshold"] = self.mean_threshold
        if self.median_threshold is not None:
            out["median_threshold"] = self.median_threshold
        return out


@dataclass(frozen=True)
class WeightFile:
    name: str
    size: int
    sha256: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightFile:
        size = int(data["size"])
        if size < 0:
            raise ValueError(f"negative weight file size: {size}")
        return cls(name=str(data["name"]), size=size, sha256=str(data["sha256"]))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    model_revision: str
    weights_merkle_root: str
    weights_files: tuple[WeightFile, ...]
    tokenizer_digest: str
    config_digest: str
    generation_config_digest: str
    quantization: QuantizationSpec
    proof_profile: ProofProfile
    publisher_kind: PublisherKind
    publisher_key_id: str
    created_at: str
    signature: str | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        model_dir: Path,
        model_id: str,
        model_revision: str,
        publisher_kind: PublisherKind,
        public_key: Ed25519PublicKey,
        proof_profile: ProofProfile | None = None,
        quantization: QuantizationSpec | None = None,
        tokenizer_file: str = "tokenizer.json",
        config_file: str = "config.json",
        generation_config_file: str = "generation_config.json",
    ) -> ModelManifest:
        weight_files = _hash_weight_shards(model_dir)
        return cls(
            model_id=model_id,
            model_revision=model_revision,
            weights_merkle_root=merkle_root(weight_files),
            weights_files=tuple(weight_files),
            tokenizer_digest=_file_digest(model_dir / tokenizer_file),
            config_digest=_file_digest(model_dir / config_file),
            generation_config_digest=_file_digest(model_dir / generation_config_file),
            quantization=quantization or QuantizationSpec(format="none", bits=16),
            proof_profile=proof_profile or ProofProfile.default(),
            publisher_kind=publisher_kind,
            publisher_key_id=_key_thumbprint(public_key),
            created_at=_utc_now(),
        )

    # ------------------------------------------------------------- sign/parse
    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "pome_manifest_version": MANIFEST_VERSION,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "created_at": self.created_at,
            "weights_merkle_root": self.weights_merkle_root,
            "weights_files": [f.to_dict() for f in self.weights_files],
            "tokenizer_digest": self.tokenizer_digest,
            "config_digest": self.config_digest,
            "generation_config_digest": self.generation_config_digest,
            "quantization": self.quantization.to_dict(),
            "proof_profile": self.proof_profile.to_dict(),
            "publisher": {"kind": str(self.publisher_kind), "key_id": self.publisher_key_id},
        }

    def digest(self) -> str:
        return digest_json(self.unsigned_dict())

    def sign(self, private_key: Ed25519PrivateKey) -> None:
        payload = _b64url(canonical_json_bytes(self.unsigned_dict()))
        signing_input = f"{_JWS_HEADER_B64}.{payload}".encode("ascii")
        object.__setattr__(self, "signature", _b64url(private_key.sign(signing_input)))

    def signed_jws(self) -> str:
        if self.signature is None:
            raise ValueError("manifest is not signed")
        payload = _b64url(canonical_json_bytes(self.unsigned_dict()))
        return f"{_JWS_HEADER_B64}.{payload}.{self.signature}"

    @classmethod
    def from_jws(cls, jws: str) -> ModelManifest:
        parts = jws.split(".")
        if len(parts) != 3:
            raise ValueError("invalid JWS format: expected 3 dot-separated segments")
        header_b64, payload_b64, sig_b64 = parts
        if header_b64 != _JWS_HEADER_B64:
            raise ValueError(f"unsupported JWS header: {header_b64}")
        data = json.loads(_b64url_decode(payload_b64))
        version = data.get("pome_manifest_version")
        if version != MANIFEST_VERSION:
            raise ValueError(f"unsupported manifest version: {version}")
        weight_files = tuple(WeightFile.from_dict(f) for f in data["weights_files"])
        if not weight_files:
            raise ValueError("manifest must contain at least one weight file")
        declared_root = str(data["weights_merkle_root"])
        computed_root = merkle_root(list(weight_files))
        if declared_root != computed_root:
            raise ValueError("weights_merkle_root does not match weights_files")
        return cls(
            model_id=str(data["model_id"]),
            model_revision=str(data["model_revision"]),
            weights_merkle_root=declared_root,
            weights_files=weight_files,
            tokenizer_digest=str(data["tokenizer_digest"]),
            config_digest=str(data["config_digest"]),
            generation_config_digest=str(data["generation_config_digest"]),
            quantization=QuantizationSpec.from_dict(data["quantization"]),
            proof_profile=ProofProfile.from_dict(data["proof_profile"]),
            publisher_kind=PublisherKind(data["publisher"]["kind"]),
            publisher_key_id=str(data["publisher"]["key_id"]),
            created_at=str(data["created_at"]),
            signature=sig_b64,
        )

    def verify_signature(self, public_key: Ed25519PublicKey) -> bool:
        if self.signature is None:
            return False
        if self.publisher_key_id != _key_thumbprint(public_key):
            return False
        payload = _b64url(canonical_json_bytes(self.unsigned_dict()))
        signing_input = f"{_JWS_HEADER_B64}.{payload}".encode("ascii")
        try:
            sig_bytes = _b64url_decode(self.signature)
            public_key.verify(sig_bytes, signing_input)
        except (InvalidSignature, ValueError, binascii.Error):
            return False
        return True

    # ---------------------------------------------------------------- verify
    def verify_files(
        self,
        model_dir: Path,
        tokenizer_file: str = "tokenizer.json",
        config_file: str = "config.json",
        generation_config_file: str = "generation_config.json",
    ) -> list[str]:
        """Return list of mismatched artifacts (empty list = all match)."""
        mismatched: list[str] = []
        if (
            not self.weights_files
            or merkle_root(list(self.weights_files)) != self.weights_merkle_root
        ):
            mismatched.append("weights_merkle_root")
        for wf in self.weights_files:
            path = model_dir / wf.name
            if (
                not path.is_file()
                or path.stat().st_size != wf.size
                or _file_digest(path) != wf.sha256
            ):
                mismatched.append(wf.name)
        for digest, name in (
            (self.tokenizer_digest, tokenizer_file),
            (self.config_digest, config_file),
            (self.generation_config_digest, generation_config_file),
        ):
            path = model_dir / name
            if not path.is_file() or _file_digest(path) != digest:
                mismatched.append(name)
        return mismatched


# ---------------------------------------------------------------------- merkle
def merkle_root(files: list[WeightFile]) -> str:
    """Domain-separated Merkle root (0x00 leaves, 0x01 internal nodes).

    Unpaired odd nodes are promoted directly rather than duplicated, preventing
    trailing-duplicate second-preimage malleability (CVE-2012-2459).
    """
    if not files:
        raise ValueError("no weight files")
    leaves = [
        sha256_hex(_MERKLE_LEAF_PREFIX + canonical_json_bytes(f.to_dict()))
        for f in sorted(files, key=lambda f: f.name)
    ]
    level = leaves
    while len(level) > 1:
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                combined = (
                    _MERKLE_NODE_PREFIX
                    + bytes.fromhex(level[i])
                    + bytes.fromhex(level[i + 1])
                )
                next_level.append(sha256_hex(combined))
            else:
                next_level.append(level[i])
        level = next_level
    return level[0]


# --------------------------------------------------------------------- helpers
def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


_JWS_HEADER_B64 = _b64url(b'{"alg":"EdDSA","typ":"JWS"}')


def _hash_weight_shards(model_dir: Path) -> list[WeightFile]:
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards under {model_dir}")
    return [WeightFile(name=p.name, size=p.stat().st_size, sha256=_file_digest(p)) for p in shards]


def _file_digest(path: Path) -> str:
    """Stream-hash a file without loading multi-GB weight shards into RAM."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _key_thumbprint(public_key: Ed25519PublicKey) -> str:
    return sha256_hex(public_key.public_bytes_raw())[:16]


def _utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build and sign a PoME model manifest")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--key", type=Path, required=True, help="Ed25519 private key (raw 32 bytes)"
    )
    parser.add_argument(
        "--publisher-kind", choices=[k.value for k in PublisherKind], default="self"
    )
    args = parser.parse_args()

    private_key = Ed25519PrivateKey.from_private_bytes(args.key.read_bytes())
    manifest = ModelManifest.build(
        model_dir=args.model_dir,
        model_id=args.model_id,
        model_revision=args.revision,
        publisher_kind=PublisherKind(args.publisher_kind),
        public_key=private_key.public_key(),
    )
    manifest.sign(private_key)
    print(manifest.signed_jws())


if __name__ == "__main__":
    main()
