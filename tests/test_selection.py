# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from long_audio.selection.additive import AdditiveScorer, centered_loss, centered_r2
from long_audio.selection.scorer import build_prompt, frame_accuracy_reward, parse_and_expand, selection_clips
from long_audio.selection.windows import budget, build_windows


def _captions(duration, step=10.0):
    return [{"start_s": t, "end_s": t + step, "description": f"cap at {t:.0f}"} for t in np.arange(0, duration, step)]


def _window(n=60, gt=None):
    caps = [{"start_s": 10.0 * i, "end_s": 10.0 * (i + 1), "description": f"cap {i}"} for i in range(n)]
    gt = gt or {"1": [{"start": 0, "end": 300, "event": "leisure"}, {"start": 300, "end": 10.0 * n, "event": "productive"}]}
    return {"window_id": "ego4d/u/0", "dataset": "ego4d", "uid": "u", "window_idx": 0, "start_s": 0.0,
            "end_s": 10.0 * n, "duration_s": 10.0 * n, "captions": caps, "budget": budget(n), "gt": gt}


def test_budget():
    assert budget(60) == 4 and budget(10) == 1 and budget(1) == 1 and budget(30) == 2


def test_build_windows_grid_and_gt_clipping():
    passes = {"1": [{"start": 0, "end": 650, "event": "leisure"}, {"start": 650, "end": 1300, "event": "food"}]}
    ws = build_windows("u", "ego4d", _captions(1300), 1300.0, passes)
    assert [len(w["captions"]) for w in ws] == [60, 60, 10]
    assert [w["budget"] for w in ws] == [4, 4, 1]
    w1 = ws[1]
    assert w1["window_id"] == "ego4d/u/1" and w1["captions"][0]["start_s"] == 0.0
    assert w1["gt"]["1"] == [{"start": 0.0, "end": 50.0, "event": "leisure"},
                             {"start": 50.0, "end": 600.0, "event": "food"}]
    assert ws[2]["duration_s"] == 100.0


def test_build_windows_last_window_ignores_captions_after_the_end():
    passes = {"1": [{"start": 600, "end": 610, "event": "leisure"}]}
    caps = [
        {"start_s": s, "end_s": e, "description": f"cap at {s:.0f}"}
        for s, e in [(609.0, 612.0), (610.0, 611.0), (611.0, 612.0)]
    ]
    ws = build_windows("u", "ego4d", caps, 610.0, passes)
    assert [w["window_idx"] for w in ws] == [1]
    assert [(c["start_s"], c["end_s"]) for c in ws[0]["captions"]] == [(9.0, 10.0)]


def test_build_windows_skips_last_window_without_captions_before_the_end():
    passes = {"1": [{"start": 0, "end": 610, "event": "leisure"}]}
    caps = [
        {"start_s": s, "end_s": s + 1.0, "description": f"cap at {s:.0f}"}
        for s in (599.0, 610.0, 611.0)
    ]
    ws = build_windows("u", "ego4d", caps, 610.0, passes)
    assert [w["window_idx"] for w in ws] == [0]


def test_selection_clips_cover_window_and_retime():
    clips = selection_clips(_window(), [20, 3, 40, 59])
    assert [c.clip for c in clips] == [3, 20, 40, 59]
    assert [(c.win_start_s, c.win_end_s) for c in clips] == [(0.0, 200.0), (200.0, 400.0), (400.0, 590.0), (590.0, 600.0)]
    assert [(c.skim_start_s, c.skim_end_s) for c in clips] == [(0, 10), (10, 20), (20, 30), (30, 40)]
    with pytest.raises(ValueError):
        selection_clips(_window(), [60])


def test_build_prompt_is_skim_format():
    prompt, _ = build_prompt(_window(), [0, 20, 40, 59])
    assert "00:40 (40s) across 4 consecutive clips" in prompt
    assert "[00:00-00:10] cap 0" in prompt and "[00:10-00:20] cap 20" in prompt and "[00:30-00:40] cap 59" in prompt
    assert "cap 1\n" not in prompt


def test_parse_expand_and_reward():
    w = _window()
    _, clips = build_prompt(w, [0, 20, 40, 59])
    raw = ('{"segments": [{"start": "00:00", "end": "00:20", "event": "leisure"},'
           ' {"start": "00:20", "end": "00:40", "event": "productive"}]}')
    segs = parse_and_expand(raw, w, clips)
    assert [(s["label"], s["start"], s["end"]) for s in segs] == [("leisure", 0.0, 400.0), ("productive", 400.0, 600.0)]
    # GT leisure 0-300, productive 300-600: 300-400 wrong -> 500/600.
    assert frame_accuracy_reward(segs, w) == pytest.approx(500 / 600)
    assert frame_accuracy_reward(parse_and_expand("", w, clips), w) == 0.0


def test_reward_averages_passes():
    w = _window(gt={"1": [{"start": 0, "end": 600, "event": "leisure"}],
                    "2": [{"start": 0, "end": 600, "event": "productive"}]})
    segs = [{"label": "leisure", "start": 0.0, "end": 600.0}]
    assert frame_accuracy_reward(segs, w) == pytest.approx(0.5)


def test_centered_loss_and_r2():
    u = torch.tensor([1.0, 2.0, 3.0, 4.0])
    subs = [[0, 1], [2, 3], [0, 3]]
    r = torch.tensor([3.0, 7.0, 5.0]) + 10.0  # offset is removed by centring
    assert float(centered_loss(u, subs, r)) == pytest.approx(0.0)
    m = centered_r2([np.array([1.0, 2.0, 3.0])], [np.array([2.0, 4.0, 6.0])])
    assert m["pearson"] == pytest.approx(1.0) and m["spearman"] == pytest.approx(1.0)
    # Spearman is per window and scale-free: a monotone but mis-scaled prediction still ranks perfectly.
    m = centered_r2([np.array([0.0, 10.0, 100.0]), np.array([3.0, 2.0, 1.0])],
                    [np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.4, 0.3])])
    assert m["spearman"] == pytest.approx(1.0) and m["r2"] < 0


class _LookupEncoder(nn.Module):
    """Stand-in for ModernBERT: an embedding per distinct caption string."""

    def __init__(self, vocab, dim=8):
        super().__init__()
        self.index = {c: i for i, c in enumerate(vocab)}
        self.emb = nn.Embedding(len(vocab), dim)
        self.dim = dim

    def forward(self, captions):
        return self.emb(torch.tensor([self.index[c] for c in captions]))


def test_length_design_matrix_matches_expansion():
    from long_audio.selection.additive import design_matrix
    x = design_matrix(_window(), [[0, 20, 40, 59]], "length")
    assert x[0, [0, 20, 40, 59]].tolist() == pytest.approx([200 / 600, 200 / 600, 190 / 600, 10 / 600])
    assert float(x.sum()) == pytest.approx(1.0)


def test_fill_chunks_skims_whole_recording():
    from scripts.selection.run_selection_cells import fill_chunks
    ws = build_windows("u", "ego4d", _captions(1300), 1300.0, {"1": [{"start": 0, "end": 1300, "event": "leisure"}]})
    kept = {0: [5, 30], 1: [0, 59], 2: [3]}
    chunks = fill_chunks(ws, kept, chunk_captions=3)
    assert [len(c["clips"]) for c in chunks] == [3, 2]
    clips = [c for ch in chunks for c in ch["clips"]]
    assert [c.src_start_s for c in clips] == [50.0, 300.0, 600.0, 1190.0, 1230.0]
    assert [(c.win_start_s, c.win_end_s) for c in clips] == [(0.0, 300.0), (300.0, 600.0), (600.0, 1190.0),
                                                            (1190.0, 1230.0), (1230.0, 1300.0)]
    assert [c.skim_start_s for c in clips] == [0.0, 10.0, 20.0, 30.0, 40.0]
    assert chunks[1]["skim_start"] == 30.0 and chunks[1]["skim_end"] == 50.0


def test_grouped_centered_loss_removes_per_group_offsets():
    from long_audio.selection.additive import grouped_centered_loss
    u = torch.tensor([1.0, 2.0, 3.0, 4.0])
    x = torch.tensor([[1.0, 1, 0, 0], [0, 0, 1, 1], [1.0, 0, 0, 0], [0, 0, 0, 1.0]])
    pred = x @ u                                   # [3, 7, 1, 4]
    groups = torch.tensor([0, 0, 1, 1])
    r = pred + torch.tensor([10.0, 10.0, -5.0, -5.0])  # different offset per group
    assert float(grouped_centered_loss(u, x, r, groups)) == pytest.approx(0.0)
    assert float(centered_loss(u, x, r)) > 1.0      # a single centring cannot absorb both offsets


def test_build_jobs_budget_sweep_names_and_sizes():
    from scripts.selection.run_selection_cells import build_jobs, scaled_budget
    assert scaled_budget(16, 60) == 16 and scaled_budget(16, 10) == 3 and scaled_budget(1, 5) == 1
    ws = build_windows("u", "ego4d", _captions(1300), 1300.0, {"1": [{"start": 0, "end": 1300, "event": "leisure"}]})
    jobs = build_jobs(["uniform", "keepall"], ws, {}, 0, "fill", 60, budgets=[2, 8])
    names = sorted({j["policy"] for j in jobs})
    assert names == ["keepall", "uniform-b2", "uniform-b8"]
    n_kept = {p: sum(len(j["chunk"]["clips"]) for j in jobs if j["policy"] == p) for p in names}
    assert n_kept == {"keepall": 130, "uniform-b2": 2 + 2 + 1, "uniform-b8": 8 + 8 + 1}
