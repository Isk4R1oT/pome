"""Unit tests for vLLM logits-row ingestion, chunked-prefill filtering, and store hygiene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pome.instrument import vllm_plugin as plugin


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin._STORE.clear()
    monkeypatch.setattr(plugin._STORE, "capture_dir", tmp_path)


def _step(slots: list[int], pos: np.ndarray | None) -> plugin._Step:
    step = plugin._Step()
    step.row_slot = np.array(slots, dtype=np.int64)
    step.row_pos = pos
    step.n_logits = len(slots)
    return step


def _prompts() -> None:
    plugin._STORE.record_prompt("reqA", [10, 11, 12])  # prompt_len=3 -> first gen row at pos=2
    plugin._STORE.record_prompt("reqB", [20, 21])  # prompt_len=2 -> first gen row at pos=1


def test_rows_attributed_by_slot_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    step = _step([7, 9, 7], np.array([3, 2, 4]))
    step.slot_to_req = {7: "reqA", 9: "reqB"}
    plugin._ingest_rows(np.zeros((3, 4)), step)
    a = plugin._STREAMS["reqA"]
    assert a.prompt_hash is not None and len(a.rows_by_pos) == 2
    b = plugin._STREAMS["reqB"]
    assert len(b.rows_by_pos) == 1
    plugin._STORE.flush_stream(a)
    assert (tmp_path / "reqA.npy").exists()
    step2 = _step([9], np.array([3]))
    step2.slot_to_req = {7: "reqA", 9: "reqB"}
    plugin._ingest_rows(np.ones((1, 4)), step2)
    assert len(plugin._STREAMS["reqB"].rows_by_pos) == 2


def test_chunked_prefill_intermediate_rows_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Intermediate chunked-prefill rows (pos < prompt_len - 1) must be dropped."""
    _setup(tmp_path, monkeypatch)
    plugin._STORE.record_prompt("reqChunked", [1, 2, 3, 4, 5, 6])  # prompt_len=6 -> keep pos >= 5
    step = _step([7, 7, 7, 7], np.array([1, 3, 5, 6]))
    step.slot_to_req = {7: "reqChunked"}
    rows = np.arange(16, dtype=np.float32).reshape(4, 4)
    plugin._ingest_rows(rows, step)
    stream = plugin._STREAMS["reqChunked"]
    assert sorted(stream.rows_by_pos.keys()) == [5, 6]
    assert np.array_equal(stream.sorted_rows()[0], rows[2])
    assert np.array_equal(stream.sorted_rows()[1], rows[3])


def test_unknown_slot_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    step = _step([99, 7], np.array([1, 2]))
    step.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((2, 4)), step)
    assert len(plugin._STREAMS["reqA"].rows_by_pos) == 1


def test_missing_prompt_defers_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    step = _step([7], np.array([5]))
    step.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), step)
    assert plugin._STREAMS["reqA"].prompt_hash is None
    plugin._STORE.record_prompt("reqA", [10, 11])
    step2 = _step([7], np.array([6]))
    step2.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), step2)
    assert plugin._STREAMS["reqA"].prompt_hash is not None
    assert len(plugin._STREAMS["reqA"].rows_by_pos) == 2


def test_repeated_position_last_write_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    s1 = _step([7], np.array([5]))
    s1.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), s1)
    s2 = _step([7], np.array([5]))
    s2.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.ones((1, 4)), s2)
    stream = plugin._STREAMS["reqA"]
    assert len(stream.rows_by_pos) == 1
    assert stream.sorted_rows()[0][0] == 1.0
