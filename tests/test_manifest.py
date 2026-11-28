from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from pome.manifest import ModelManifest, PublisherKind, WeightFile, merkle_root


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"fake-shard-1" * 100)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"fake-shard-2" * 50)
    (tmp_path / "tokenizer.json").write_bytes(b'{"model": "tok"}')
    (tmp_path / "config.json").write_bytes(b'{"hidden_size": 64}')
    (tmp_path / "generation_config.json").write_bytes(b'{"temp": 0.7}')
    return tmp_path


Keypair = tuple[Ed25519PrivateKey, Ed25519PublicKey]


@pytest.fixture
def keypair() -> Keypair:
    private_key = Ed25519PrivateKey.generate()
    return private_key, private_key.public_key()


def test_manifest_build_and_verify(model_dir: Path, keypair: Keypair) -> None:
    private_key, public_key = keypair
    manifest = ModelManifest.build(
        model_dir=model_dir,
        model_id="test/model",
        model_revision="abc123",
        publisher_kind=PublisherKind.UPSTREAM,
        public_key=public_key,
    )
    manifest.sign(private_key)
    assert manifest.verify_signature(public_key)
    assert manifest.verify_files(model_dir) == []


def test_manifest_tampered_weight_detected(model_dir: Path, keypair: Keypair) -> None:
    private_key, public_key = keypair
    manifest = ModelManifest.build(
        model_dir=model_dir,
        model_id="test/model",
        model_revision="abc123",
        publisher_kind=PublisherKind.SELF,
        public_key=public_key,
    )
    manifest.sign(private_key)
    shard = model_dir / "model-00001-of-00002.safetensors"
    shard.write_bytes(b"tampered" * 100)
    assert "model-00001-of-00002.safetensors" in manifest.verify_files(model_dir)


def test_jws_roundtrip(model_dir: Path, keypair: Keypair) -> None:
    private_key, public_key = keypair
    manifest = ModelManifest.build(
        model_dir=model_dir,
        model_id="test/model",
        model_revision="abc123",
        publisher_kind=PublisherKind.SELF,
        public_key=public_key,
    )
    manifest.sign(private_key)
    parsed = ModelManifest.from_jws(manifest.signed_jws())
    assert parsed.digest() == manifest.digest()
    assert parsed.verify_signature(public_key)


def test_jws_tamper_rejected(model_dir: Path, keypair: Keypair) -> None:
    private_key, public_key = keypair
    manifest = ModelManifest.build(
        model_dir=model_dir,
        model_id="test/model",
        model_revision="abc123",
        publisher_kind=PublisherKind.SELF,
        public_key=public_key,
    )
    manifest.sign(private_key)
    parsed = ModelManifest.from_jws(manifest.signed_jws())
    object.__setattr__(parsed, "tokenizer_digest", "0" * 64)
    assert not parsed.verify_signature(public_key)


def test_merkle_root_order_independent() -> None:
    files = [
        WeightFile(name="b.safetensors", size=1, sha256="bb" * 32),
        WeightFile(name="a.safetensors", size=1, sha256="aa" * 32),
    ]
    assert merkle_root(files) == merkle_root(list(reversed(files)))
