"""Tests for PoRW (Proof of Resident Weights via .safetensors HTTP Range + Fiat-Shamir)."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from pome.porw import (
    HttpRangeReader,
    LocalFileRangeReader,
    NumpyWeightProvider,
    ResidencyChallenge,
    ResidencyProof,
    SafetensorsIndex,
    prove_residency,
    verify_residency,
    write_safetensors,
)


def _make_shard(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    w0 = rng.normal(size=(64, 128)).astype(np.float32)
    w1 = rng.normal(size=(48, 128)).astype(np.float32)
    w2 = rng.normal(size=(32, 64)).astype(np.float32)
    path = tmp_path / "model.safetensors"
    write_safetensors(
        path,
        {
            "layers.0.proj.weight": (w0, "BF16"),
            "layers.1.proj.weight": (w1, "F16"),
            "layers.2.proj.weight": (w2, "F32"),
        },
    )
    return path, {
        "layers.0.proj.weight": w0,
        "layers.1.proj.weight": w1,
        "layers.2.proj.weight": w2,
    }


def test_porw_honest_bf16_f16_f32_roundtrip(tmp_path: Path) -> None:
    shard_path, weights = _make_shard(tmp_path)
    reader = LocalFileRangeReader(shard_path)
    index = SafetensorsIndex.from_reader(reader)
    assert set(index.tensors) == set(weights)

    challenge = ResidencyChallenge(
        manifest_ref="m" * 64,
        seed="deadbeef" * 4,
        tensors=("layers.0.proj.weight", "layers.1.proj.weight", "layers.2.proj.weight"),
        num_openings=16,
        max_latency_ms=5000.0,
    )
    proof = prove_residency(challenge, index, NumpyWeightProvider(weights))

    # Serialize/deserialize roundtrip
    restored = ResidencyProof.from_dict(proof.to_dict())
    assert restored == proof

    verdict = verify_residency(challenge, restored, index, reader)
    assert verdict.passed, verdict.reason
    assert verdict.opened_rows == 16
    # Verify verifier fetched only a tiny fraction of the total shard size
    shard_size = shard_path.stat().st_size
    assert verdict.bytes_fetched < shard_size * 0.25


def test_porw_rejects_substituted_weights(tmp_path: Path) -> None:
    shard_path, _honest_weights = _make_shard(tmp_path)
    reader = LocalFileRangeReader(shard_path)
    index = SafetensorsIndex.from_reader(reader)

    rng = np.random.default_rng(999)
    fake_weights = {
        "layers.0.proj.weight": rng.normal(size=(64, 128)).astype(np.float32),
        "layers.1.proj.weight": rng.normal(size=(48, 128)).astype(np.float32),
    }
    challenge = ResidencyChallenge(
        manifest_ref="m" * 64,
        seed="cafebabe" * 4,
        tensors=("layers.0.proj.weight", "layers.1.proj.weight"),
        num_openings=12,
        max_latency_ms=5000.0,
    )
    proof = prove_residency(challenge, index, NumpyWeightProvider(fake_weights))
    verdict = verify_residency(challenge, proof, index, reader)
    assert not verdict.passed
    assert "dot-product mismatch" in verdict.reason


def test_porw_rejects_deadline_violation(tmp_path: Path) -> None:
    shard_path, weights = _make_shard(tmp_path)
    reader = LocalFileRangeReader(shard_path)
    index = SafetensorsIndex.from_reader(reader)
    challenge = ResidencyChallenge(
        manifest_ref="m" * 64,
        seed="1234" * 8,
        tensors=("layers.0.proj.weight",),
        num_openings=8,
        max_latency_ms=100.0,
    )
    proof = prove_residency(challenge, index, NumpyWeightProvider(weights))
    # Simulate SSD/CPU offload taking 450 ms (> 100 ms VRAM deadline)
    verdict = verify_residency(challenge, proof, index, reader, observed_latency_ms=450.0)
    assert not verdict.passed
    assert "deadline" in verdict.reason


def test_porw_rejects_tampered_merkle_opening(tmp_path: Path) -> None:
    shard_path, weights = _make_shard(tmp_path)
    reader = LocalFileRangeReader(shard_path)
    index = SafetensorsIndex.from_reader(reader)
    challenge = ResidencyChallenge(
        manifest_ref="m" * 64,
        seed="abcd" * 8,
        tensors=("layers.0.proj.weight", "layers.1.proj.weight"),
        num_openings=10,
        max_latency_ms=5000.0,
    )
    proof = prove_residency(challenge, index, NumpyWeightProvider(weights))
    bad_first = type(proof.openings[0])(
        round_idx=proof.openings[0].round_idx,
        row_idx=proof.openings[0].row_idx,
        value=proof.openings[0].value + 1.0,
        block_values=proof.openings[0].block_values,
        merkle_path=proof.openings[0].merkle_path,
    )
    tampered = ResidencyProof(
        challenge_digest=proof.challenge_digest,
        round_roots=proof.round_roots,
        openings=(bad_first, *proof.openings[1:]),
        prover_elapsed_ms=proof.prover_elapsed_ms,
    )
    verdict = verify_residency(challenge, tampered, index, reader)
    assert not verdict.passed
    assert "Merkle" in verdict.reason


def test_porw_over_real_http_range_server(tmp_path: Path) -> None:
    """End-to-end 0-GB verifier fetching only HTTP 206 byte ranges from a remote shard."""
    shard_path, weights = _make_shard(tmp_path)
    blob = shard_path.read_bytes()

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng_hdr = self.headers.get("Range")
            assert rng_hdr and rng_hdr.startswith("bytes=")
            start_s, end_s = rng_hdr.removeprefix("bytes=").split("-")
            start, end = int(start_s), int(end_s)
            part = blob[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reader = HttpRangeReader(f"http://127.0.0.1:{port}/model.safetensors")
        index = SafetensorsIndex.from_reader(reader)
        challenge = ResidencyChallenge(
            manifest_ref="m" * 64,
            seed="feedface" * 4,
            tensors=("layers.0.proj.weight", "layers.2.proj.weight"),
            num_openings=10,
            max_latency_ms=5000.0,
        )
        proof = prove_residency(challenge, index, NumpyWeightProvider(weights))
        verdict = verify_residency(challenge, proof, index, reader)
        assert verdict.passed, verdict.reason
        assert verdict.bytes_fetched < len(blob) * 0.25
    finally:
        server.shutdown()
        server.server_close()
