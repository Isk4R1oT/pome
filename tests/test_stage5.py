"""Stage 5 components: trajectories, adaptive audit, Tier FULL attestation."""

from __future__ import annotations

from pome.attestation import AttestationBlock, StaticKeyBackend, parse_attestation
from pome.audit import Auditor, AuditPolicy
from pome.envelope import ResponseEnvelope, request_digest
from pome.trajectory import GENESIS, Trajectory, TrajectoryError


def _env(prev: str = "") -> ResponseEnvelope:
    return ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest=request_digest([1], {"temperature": 0.0}),
        chunks=[((1, 2), b"p")],
        nonce="n",
        engine_name="e",
        engine_version="1",
        engine_gpu="g",
        issued_at="2026-11-26T00:00:00Z",
        prev_ref=prev,
    )


def test_trajectory_chain_links() -> None:
    t = Trajectory()
    e1 = _env(prev=GENESIS)
    t.append(e1)
    e2 = _env(prev=e1.chain_head)
    t.append(e2)
    assert len(t.links) == 2


def test_trajectory_tamper_detected() -> None:
    t = Trajectory()
    e1 = _env(prev=GENESIS)
    t.append(e1)
    forged = _env(prev="f" * 64)  # does not follow e1
    try:
        t.append(forged)
    except TrajectoryError:
        pass
    else:  # pragma: no cover
        raise AssertionError("tampered link accepted")


def test_prev_ref_roundtrip() -> None:
    e = _env(prev="a" * 64)
    assert ResponseEnvelope.from_json(e.to_json()).prev_ref == "a" * 64


def test_auditor_decay_and_violation() -> None:
    a = Auditor(AuditPolicy(initial_rate=0.2, min_rate=0.02, decay=0.7, window=2))
    assert a.state("op").rate == 0.2
    a.on_clean("op")
    a.on_clean("op")  # window reached -> decay
    assert abs(a.state("op").rate - 0.14) < 1e-9
    a.on_violation("op")
    assert a.state("op").rate == 1.0


def test_attestation_backend_and_parse() -> None:
    block = AttestationBlock(nras_token="t", tee_measurement="m", evidence="e")
    trusted = StaticKeyBackend(trusted_prefix=block.digest()[:8])
    assert trusted.verify(block)
    assert not trusted.verify(AttestationBlock("x", "y", "z"))
    parsed = parse_attestation(
        {"nras_token": "t", "tee_measurement": "m", "evidence": "e"}
    )
    assert parsed == block
