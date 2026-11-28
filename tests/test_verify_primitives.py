"""Open verify-side primitives: receipts, transparency chain, signed pools.

These run without the cloud service — they are the client-side half of the
product plane and belong to the public repo.
"""

from __future__ import annotations

from pome.pool import PoolSigner, verify_pool
from pome.receipts import ReceiptSigner, verify_receipt
from pome.registry import TransparencyLog


def test_receipt_sign_verify_roundtrip() -> None:
    signer = ReceiptSigner()
    r = signer.issue("m" * 64, "rq", "rs", "VERIFIED-SOFT", "proofs 1/1", "op-1")
    assert verify_receipt(r, signer.public_key)
    other = ReceiptSigner()
    assert not verify_receipt(r, other.public_key)


def test_signer_from_env_survives_restart(monkeypatch) -> None:  # noqa: ANN001
    first = ReceiptSigner()
    monkeypatch.setenv("POME_SERVICE_KEY", first.private_key.private_bytes_raw().hex())
    restored = ReceiptSigner.from_env()
    assert restored.key_id == first.key_id
    r = first.issue("m" * 64, "rq", "rs", "VERIFIED-SOFT", "", "prov")
    assert verify_receipt(r, restored.public_key)  # old receipts verify after restart
    monkeypatch.delenv("POME_SERVICE_KEY")
    assert ReceiptSigner.from_env().key_id != first.key_id  # no env -> ephemeral


def test_transparency_chain_and_tamper() -> None:
    log = TransparencyLog()
    e1 = log.register("d1", "jws1")
    e2 = log.register("d2", "jws2")
    assert e2.prev_hash == e1.entry_hash
    assert log.verify_chain()
    assert log.lookup("d1") is not None and log.lookup("nope") is None
    # tamper: change an entry in place
    object.__setattr__(log.entries[0], "manifest_digest", "evil")
    assert not log.verify_chain()


def test_pool_sign_verify() -> None:
    signer = PoolSigner()
    pool = signer.sign("p", 1, [{"prompt": "x", "expected_prefix": [1]}])
    assert verify_pool(pool, signer.private_key.public_key())
    assert not verify_pool(pool, PoolSigner().private_key.public_key())
