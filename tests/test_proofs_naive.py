import numpy as np
import pytest

from pome.proofs.base import ProofValidationError
from pome.proofs.naive import NaiveCongruenceEngine


def test_honest_roundtrip() -> None:
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    tokens = np.arange(8, dtype=np.int64)
    proof = engine.commit_chunk(hidden, tokens)
    engine.validate_chunk(proof, hidden, tokens)  # must not raise


def test_weight_substitution_detected() -> None:
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    tokens = np.arange(8, dtype=np.int64)
    proof = engine.commit_chunk(hidden, tokens)
    perturbed = hidden + np.random.default_rng(1).normal(scale=5.0, size=hidden.shape).astype(
        np.float32
    )
    with pytest.raises(ProofValidationError):
        engine.validate_chunk(proof, perturbed, tokens)


def test_token_change_detected() -> None:
    engine = NaiveCongruenceEngine(chunk_size=8, top_k=8)
    hidden = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    tokens = np.arange(8, dtype=np.int64)
    proof = engine.commit_chunk(hidden, tokens)
    swapped = tokens.copy()
    swapped[3] = 999
    with pytest.raises(ProofValidationError):
        engine.validate_chunk(proof, hidden, swapped)


def test_float_noise_within_tolerance() -> None:
    engine = NaiveCongruenceEngine(chunk_size=64, top_k=8)
    hidden = np.random.default_rng(0).normal(size=(64, 256)).astype(np.float32)
    tokens = np.arange(64, dtype=np.int64)
    proof = engine.commit_chunk(hidden, tokens)
    noisy = (
        hidden.astype(np.float64) * np.random.default_rng(2).normal(1.0, 0.001, hidden.shape)
    ).astype(np.float32)
    engine.validate_chunk(proof, noisy, tokens)  # 0.1% multiplicative noise must pass
