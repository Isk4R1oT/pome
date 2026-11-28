from pome.envelope import ResponseEnvelope, request_digest


def _envelope(n_chunks: int = 3) -> ResponseEnvelope:
    chunks = [((1, 2, 3), f"proof-{i}".encode()) for i in range(n_chunks)]
    return ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest=request_digest([10, 11], {"temperature": 0.7}),
        chunks=chunks,
        nonce="nonce-1",
        engine_name="vllm",
        engine_version="0.32.0",
        engine_gpu="RTX 4090",
        issued_at="2026-11-23T00:00:00Z",
    )


def test_chain_valid() -> None:
    assert _envelope().verify_chain()


def test_tampered_chunk_detected() -> None:
    env = _envelope()
    tampered_chunk = type(env.chunks[1])(
        index=1,
        token_ids=(9, 9, 9),
        proof=env.chunks[1].proof,
        prev_digest=env.chunks[1].prev_digest,
    )
    tampered = ResponseEnvelope(
        manifest_ref=env.manifest_ref,
        request_digest=env.request_digest,
        chunks=(env.chunks[0], tampered_chunk, env.chunks[2]),
        issued_at=env.issued_at,
        nonce=env.nonce,
        tier_hint=env.tier_hint,
        engine_name=env.engine_name,
        engine_version=env.engine_version,
        engine_gpu=env.engine_gpu,
    )
    assert not tampered.verify_chain()


def test_reorder_detected() -> None:
    env = _envelope()
    reordered = ResponseEnvelope(
        manifest_ref=env.manifest_ref,
        request_digest=env.request_digest,
        chunks=(env.chunks[1], env.chunks[0], env.chunks[2]),
        issued_at=env.issued_at,
        nonce=env.nonce,
        tier_hint=env.tier_hint,
        engine_name=env.engine_name,
        engine_version=env.engine_version,
        engine_gpu=env.engine_gpu,
    )
    assert not reordered.verify_chain()


def test_json_roundtrip() -> None:
    env = _envelope()
    parsed = ResponseEnvelope.from_json(env.to_json())
    assert parsed == env
    assert parsed.verify_chain()


def test_request_digest_binding() -> None:
    assert request_digest([1, 2], {"temperature": 0.7}) != request_digest(
        [1, 3], {"temperature": 0.7}
    )
    assert request_digest([1, 2], {"temperature": 0.7}) == request_digest(
        [1, 2], {"temperature": 0.7}
    )


def test_client_nonce_roundtrip() -> None:
    env = ResponseEnvelope.assemble(
        manifest_ref="m" * 64,
        request_digest=request_digest([1], {"temperature": 0.0}),
        chunks=[((1, 2), b"p")],
        nonce="n",
        engine_name="e",
        engine_version="1",
        engine_gpu="g",
        issued_at="2026-11-25T00:00:00Z",
        client_nonce="client-challenge-1",
    )
    parsed = ResponseEnvelope.from_json(env.to_json())
    assert parsed.client_nonce == "client-challenge-1"
    assert parsed.verify_chain()
