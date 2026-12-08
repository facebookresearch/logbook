# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from long_audio.selection.e2e import e2e_prompt, parse_expand, skim_plan, window_subset_clips


def _window(start=600.0, n=60):
    caps = [{"start_s": 10.0 * i, "end_s": 10.0 * (i + 1), "description": f"c{i}"} for i in range(n)]
    gt = {"1": [{"start": 0, "end": 600, "event": "leisure"}]}
    return {"window_id": "ego4d/u/1", "dataset": "ego4d", "uid": "u", "window_idx": 1, "start_s": start,
            "end_s": start + 10.0 * n, "duration_s": 10.0 * n, "captions": caps, "budget": 4, "gt": gt}


def test_window_subset_clips_shift_src_only():
    rel, src = window_subset_clips(_window(), [0, 20, 40, 59])
    assert [c.src_start_s for c in rel] == [0.0, 200.0, 400.0, 590.0]
    assert [c.src_start_s for c in src] == [600.0, 800.0, 1000.0, 1190.0]
    assert [(c.win_start_s, c.skim_start_s) for c in src] == [(c.win_start_s, c.skim_start_s) for c in rel]


def test_prompt_and_parse_expand():
    w = _window()
    rel, _ = window_subset_clips(w, [0, 20, 40, 59])
    plan = skim_plan("ego4d", 0.0, 40.0)
    prompt = e2e_prompt("ego4d", plan)
    assert "description" in prompt.lower()
    raw = ('{"segments": [{"start": "00:00", "end": "00:24", "event": "leisure", "description": "chat"},'
           ' {"start": "00:24", "end": "00:40", "event": "productive", "description": "cook"}]}')
    segs = parse_expand(raw, "ego4d", plan, rel)
    assert [(s["label"], s["start"], s["end"]) for s in segs] == [("leisure", 0.0, 400.0), ("productive", 400.0, 600.0)]
    assert segs[0]["description"] == "chat"
    assert parse_expand("", "ego4d", plan, rel) == []


def test_e2e_fill_cells_written(tmp_path):
    import json
    from long_audio.selection.windows import build_windows
    from scripts.selection.run_selection_cells import build_jobs, write_cells
    caps = [{"start_s": t, "end_s": t + 10.0, "description": f"c{t:.0f}"} for t in range(0, 1300, 10)]
    ws = build_windows("u", "ego4d", caps, 1300.0, {"1": [{"start": 0, "end": 1300, "event": "leisure"}]})
    jobs = build_jobs(["uniform"], ws, {}, 0, "fill", 60, budgets=[4], arch="e2e")
    assert len(jobs) == 1 and jobs[0]["plan"].chunk_start_s == 0.0
    n_s = jobs[0]["chunk"]["skim_end"]
    raw = json.dumps({"segments": [{"start": "00:00", "end": f"{int(n_s) // 60:02d}:{int(n_s) % 60:02d}", "event": "leisure",
                                    "description": "x"}]})
    write_cells(jobs, [(raw, "stop")], tmp_path, "fill", "e2e", "qwen3-omni")
    cell = tmp_path / "e2e_qwen3-omni_selfill-uniform-b4" / "ego4d"
    rec = json.loads((cell / "u" / "chunk_00000.json").read_text())
    assert rec["segments_abs"][0]["start"] == 0.0 and rec["segments_abs"][-1]["end"] == 1300.0
    assert json.loads((cell / "run_index.json").read_text())["n_videos"] == 1


def test_label_majority_handles_fine_segments():
    from long_audio.inference.skim import expand_segments_by_label
    w = _window()
    rel, _ = window_subset_clips(w, [0, 20, 40, 59])
    # slot 0 (0-10) split into 1-4 s pieces: leisure 3+4 = 7 s, food 3 s; slots 1-3 one segment each
    segs = [{"label": "leisure", "start": 0, "end": 3, "description": "a"},
            {"label": "food", "start": 3, "end": 6, "description": "b"},
            {"label": "leisure", "start": 6, "end": 10, "description": "a"},
            {"label": "leisure", "start": 10, "end": 20, "description": "c"},
            {"label": "productive", "start": 20, "end": 40, "description": "d"}]
    out = expand_segments_by_label(segs, rel)
    assert [(s["label"], s["start"], s["end"]) for s in out] == [("leisure", 0.0, 400.0), ("productive", 400.0, 600.0)]
    assert out[0]["description"] == "a b c" and out[1]["description"] == "d"
    assert expand_segments_by_label([], rel) == []


def test_snapshot_trigger_rules():
    from long_audio.selection.snapshot import scaled_k, snapshot_times, uniform_triggers
    w = _window(start=600.0)
    assert snapshot_times(w, [0, 29]) == [10.0, 300.0]  # frame right after chunk j: 10 * (j + 1)
    assert uniform_triggers(60, 1) == [29] and uniform_triggers(60, 4) == [11, 23, 35, 47]
    assert all(j <= 58 for k in (1, 2, 4, 8) for j in uniform_triggers(60, k))
    assert scaled_k(8, 60) == 8 and scaled_k(8, 5) == 1 and scaled_k(1, 2) == 1
