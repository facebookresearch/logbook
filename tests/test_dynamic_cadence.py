# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import json

import numpy as np
import pytest

from long_audio.boundary.dynamic_cadence import (
    cell_suffix,
    load_scores,
    select_rows,
    snapshot_times,
)


def test_anchor_only_when_nothing_exceeds():
    assert snapshot_times(np.zeros(10), threshold=0.5, duration_s=100.0) == [0.0]


def test_trigger_lands_at_end_of_novel_clip():
    # dist[1] scores the 3rd window [14, 21) -> snapshot at 21 s.
    dist = np.array([0.0, 0.9, 0.0])
    assert snapshot_times(dist, threshold=0.5, duration_s=100.0) == [0.0, 21.0]


def test_latency_and_duration_clip():
    dist = np.array([0.9, 0.0, 0.9, 0.9])  # triggers at manifest 14, 28, 35
    assert snapshot_times(dist, threshold=0.5, duration_s=40.0, latency_s=1.0) == [0.0, 15.0, 29.0, 36.0]
    # At or past the manifest end -> dropped.
    assert snapshot_times(dist, threshold=0.5, duration_s=29.0) == [0.0, 14.0, 28.0]


def test_negative_latency_rejected():
    with pytest.raises(ValueError):
        snapshot_times(np.zeros(3), threshold=0.5, duration_s=10.0, latency_s=-1.0)


def test_select_rows_exact_lag_and_missing():
    rows = [{"start_s": float(t), "description": str(t)} for t in (0, 1, 2, 3, 5, 6)]
    got = select_rows(rows, [0.0, 2.0, 4.0, 4.5, 10.0], max_lag_s=1.0)
    # 4.0 -> 5 (lag 1), 4.5 -> 5 (dup), 10 -> none
    assert [r["start_s"] for r in got] == [0.0, 2.0, 5.0]


def test_load_scores_checks_stride_and_grid(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"stride_s": 7, "grid": "manifest"}))
    (tmp_path / "scores.jsonl").write_text(json.dumps({"uid": "a", "dist": [0.1, 0.2]}) + "\n")
    assert load_scores(tmp_path / "scores.jsonl")["a"].tolist() == [0.1, 0.2]
    (tmp_path / "meta.json").write_text(json.dumps({"stride_s": 5, "grid": "manifest"}))
    with pytest.raises(ValueError):
        load_scores(tmp_path / "scores.jsonl")
    (tmp_path / "meta.json").write_text(json.dumps({"stride_s": 7}))  # old raw-FLAC-grid dump
    with pytest.raises(ValueError):
        load_scores(tmp_path / "scores.jsonl")


def test_cell_suffix():
    assert cell_suffix(0.5, 0.0) == "dynT0.5L0s"
