"""Unit tests for the logits-rows ingestion (engine-blessed attribution)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pome.instrument import vllm_plugin as plugin


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin._STREAMS.clear()
    monkeypatch.setattr(plugin, "_CAPTURE_DIR", tmp_path)


def _step(slots: list[int], pos: np.ndarray | None) -> plugin._Step:
    step = plugin._Step()
    step.row_slot = np.array(slots, dtype=np.int64)
    step.row_pos = pos
    step.n_logits = len(slots)
    return step


def _prompts() -> None:
    plugin._PROMPTS.clear()
    plugin._PROMPTS["reqA"] = [10, 11, 12]
    plugin._PROMPTS["reqB"] = [20, 21]


def test_rows_attributed_by_slot_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    step = _step([7, 9, 7], np.array([3, 2, 4]))
    step.slot_to_req = {7: "reqA", 9: "reqB"}
    plugin._ingest_rows(np.zeros((3, 4)), step)
    a = plugin._STREAMS["reqA"]
    assert a.prompt_hash is not None and len(a.rows_by_pos) == 2
    b = plugin._STREAMS["reqB"]
    assert len(b.rows_by_pos) == 1
    a.flush()  # throttled async flush is timing-dependent; flush explicitly
    assert (tmp_path / f"{a.prompt_hash}.npy").exists()
    # second step appends in generation order
    step2 = _step([9], np.array([3]))
    step2.slot_to_req = {7: "reqA", 9: "reqB"}
    plugin._ingest_rows(np.ones((1, 4)), step2)
    assert len(plugin._STREAMS["reqB"].rows_by_pos) == 2


def test_unknown_slot_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    step = _step([99, 7], np.array([1, 2]))
    step.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((2, 4)), step)
    assert len(plugin._STREAMS["reqA"].rows_by_pos) == 1


def test_missing_prompt_defers_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    plugin._PROMPTS.clear()
    step = _step([7], np.array([5]))
    step.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), step)  # no prompt known yet
    assert plugin._STREAMS["reqA"].prompt_hash is None
    plugin._PROMPTS["reqA"] = [10, 11]
    step2 = _step([7], np.array([6]))
    step2.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), step2)
    assert plugin._STREAMS["reqA"].prompt_hash is not None
    assert len(plugin._STREAMS["reqA"].rows_by_pos) == 2


def test_repeated_position_last_write_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch)
    _prompts()
    s1 = _step([7], np.array([5]))
    s1.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.zeros((1, 4)), s1)
    s2 = _step([7], np.array([5]))  # same position recomputed
    s2.slot_to_req = {7: "reqA"}
    plugin._ingest_rows(np.ones((1, 4)), s2)
    stream = plugin._STREAMS["reqA"]
    assert len(stream.rows_by_pos) == 1
    assert stream.sorted_rows()[0][0] == 1.0  # last write won
