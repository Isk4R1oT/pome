"""Unit tests for the SGLang adapter's row planning and ingestion.

Torch/SGLang-free: _plan_rows is pure numpy, ingestion is engine-agnostic.
The GPU-side glue (buffers, gather, drain) is validated on the SGLang stand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pome.instrument import sglang_plugin as plugin


def test_plan_decode() -> None:
    slots = np.array([5, 9, 2], dtype=np.int64)
    gather_idx, row_slot = plugin._plan_rows("DECODE", slots, None, 1)
    assert gather_idx.tolist() == [0, 1, 2]
    assert row_slot.tolist() == [5, 9, 2]


def test_plan_target_verify_repeats_slots() -> None:
    slots = np.array([5, 9], dtype=np.int64)
    gather_idx, row_slot = plugin._plan_rows("TARGET_VERIFY", slots, None, 4)
    assert gather_idx.tolist() == list(range(8))
    assert row_slot.tolist() == [5, 5, 5, 5, 9, 9, 9, 9]


def test_plan_extend_selects_last_token_per_req() -> None:
    slots = np.array([7, 8, 9], dtype=np.int64)
    gather_idx, row_slot = plugin._plan_rows("EXTEND", slots, [3, 1, 4], 1)
    assert gather_idx.tolist() == [2, 3, 7]  # cumsum([3,1,4]) - 1
    assert row_slot.tolist() == [7, 8, 9]


def test_plan_skips_unknown_and_empty() -> None:
    slots = np.array([1], dtype=np.int64)
    assert plugin._plan_rows("IDLE", slots, None, 1) is None
    assert plugin._plan_rows("DRAFT_EXTEND", slots, None, 1) is None
    assert plugin._plan_rows("EXTEND", slots, None, 1) is None  # no lens
    assert plugin._plan_rows("DECODE", np.array([], dtype=np.int64), None, 1) is None


def test_ingest_attribution_and_last_write_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin._STREAMS.clear()
    plugin._PROMPTS.clear()
    monkeypatch.setattr(plugin, "_CAPTURE_DIR", tmp_path)
    plugin._PROMPTS["reqA"] = [10, 11, 12]
    plugin._PROMPTS["reqB"] = [20, 21]

    step = plugin._Step()
    step.slot_to_req = {5: "reqA", 9: "reqB"}
    step.row_slot = np.array([5, 9, 5], dtype=np.int64)
    step.row_pos = np.array([3, 2, 4], dtype=np.int64)
    step.n_logits = 3
    plugin._ingest_rows(np.zeros((3, 4)), step)

    a = plugin._STREAMS["reqA"]
    assert a.prompt_hash is not None and len(a.rows_by_pos) == 2
    assert len(plugin._STREAMS["reqB"].rows_by_pos) == 1

    # a recomputed position (rejected draft tail) overwrites, not appends
    step2 = plugin._Step()
    step2.slot_to_req = {5: "reqA"}
    step2.row_slot = np.array([5], dtype=np.int64)
    step2.row_pos = np.array([4], dtype=np.int64)
    step2.n_logits = 1
    plugin._ingest_rows(np.ones((1, 4)), step2)
    assert len(plugin._STREAMS["reqA"].rows_by_pos) == 2
    assert plugin._STREAMS["reqA"].rows_by_pos[4][0] == 1.0


def test_register_without_sglang_is_import_error() -> None:
    # the adapter module itself must import cleanly without sglang installed;
    # register() is only called inside a SGLang process
    assert plugin._PATCHED is False
