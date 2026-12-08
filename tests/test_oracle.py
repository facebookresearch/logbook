# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest

from long_audio.boundary.dynamic_cadence import snapshot_times
from long_audio.boundary.oracle import (
    event_start_clips,
    gt_change_times,
    oracle_dist,
    oracle_snapshot_times,
)
from long_audio.inference.skim import keep_msclap


def test_gt_change_times_merges_equal_labels():
    acts = [{"start": 0, "end": 285.02, "event": "a"}, {"start": 285.02, "end": 555.02, "event": "a"},
            {"start": 555.02, "end": 900, "event": "b"}]
    assert gt_change_times(acts) == [555.02]


def test_oracle_marks_clip_where_event_starts():
    # Change at 285.02 s lies in clip 40 = [280, 287): that clip starts the event.
    dist = oracle_dist([285.02], n_clips=100)
    assert np.flatnonzero(dist).tolist() == [39]  # dist[j] scores clip j+1
    assert event_start_clips([285.02, 7.0 * 50], 100) == [40, 50]  # on-edge change starts clip 50


def test_oracle_snapshot_fires_like_perfect_msclap():
    dist = oracle_dist([285.02], n_clips=100)
    # snapshot_times fires at 7(j+2) = 287 s: end of the clip containing the change.
    assert snapshot_times(dist, threshold=0.5, duration_s=700.0) == [0.0, 287.0]
    assert oracle_snapshot_times([285.02], 700.0, n=1) == [0.0, 287.0]


def test_oracle_snapshot_n_frames_stop_at_next_change():
    t = oracle_snapshot_times([100.0, 175.0], 400.0, n=4, gap_s=30.0)
    # start event: 0, 30, 60, 90 (< 100); change 100 -> 105, 135, 165 (< 175);
    # change 175 -> 182, 212, 242, 272.
    assert t == [0.0, 30.0, 60.0, 90.0, 105.0, 135.0, 165.0, 182.0, 212.0, 242.0, 272.0]
    with pytest.raises(ValueError):
        oracle_snapshot_times([100.0], 400.0, n=0)


def test_keep_runs_consecutive_and_strided():
    dist = oracle_dist([285.02], n_clips=100)  # event starts: clip 0 and clip 40
    assert keep_msclap(dist, 0.5, 100) == [0, 40]
    assert keep_msclap(dist, 0.5, 100, run_length=4) == [0, 1, 2, 3, 40, 41, 42, 43]
    assert keep_msclap(dist, 0.5, 100, run_length=4, run_stride=4) == [0, 4, 8, 12, 40, 44, 48, 52]


def test_keep_runs_stop_before_next_event_and_end():
    dist = np.zeros(9)
    dist[1] = 1.0  # event starts at clip 2
    assert keep_msclap(dist, 0.5, 10, run_length=4) == [0, 1, 2, 3, 4, 5]
    assert keep_msclap(dist, 0.5, 10, run_length=4, run_stride=4) == [0, 2, 6]
    with pytest.raises(ValueError):
        keep_msclap(dist, 0.5, 10, run_length=0)


def test_run_cascade_snapshot_times_mode(tmp_path):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.run_cascade import _maybe_load_visual_descriptions

    caps = tmp_path / "captions.jsonl"
    caps.write_text("".join(json.dumps({"uid": "u", "frame_idx": t, "t_s": float(t), "caption": f"f{t}"}) + "\n"
                            for t in range(0, 400)))
    times = tmp_path / "times.json"
    times.write_text(json.dumps({"u": [0.0, 287.0, 317.5]}))
    args = SimpleNamespace(visual_descriptions_path=str(caps), visual_stride_s=1.0, visual_cadence_s=None,
                           visual_cadence_dynamic=None, visual_snapshot_times=str(times))
    out = _maybe_load_visual_descriptions(args, videos={"u": {"duration": 400.0}})
    assert [r["start_s"] for r in out["u"]] == [0.0, 287.0, 318.0]  # first row at or after each time


def test_run_skim_oracle_cell_names():
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.run_skim import _settings

    base = dict(skim_thresholds=[0.5], skim_uniform_strides=None)
    names = [s for s, _ in _settings(SimpleNamespace(**base, skim_run_lengths=[1, 4], skim_run_stride=1,
                                                     skim_label="oracle-change"))]
    assert names == ["oracle-change-n1", "oracle-change-n4"]
    names = [s for s, _ in _settings(SimpleNamespace(**base, skim_run_lengths=[4], skim_run_stride=4,
                                                     skim_label="oracle-change"))]
    assert names == ["oracle-change-gap28-n4"]
    names = [s for s, _ in _settings(SimpleNamespace(**base, skim_run_lengths=[1], skim_run_stride=1,
                                                     skim_label="msclap"))]
    assert names == ["msclapT0.5"]  # original MSCLAP cell names unchanged
