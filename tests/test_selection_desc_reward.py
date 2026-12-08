# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from long_audio.selection.desc_reward import (Vocab, covered, direction_keys, f1_from_counts, pred_atoms,
                                              window_gt_atoms)


def test_window_gt_atoms_clip_to_window():
    video = {"passes": {"1": {"slices": [{"start": 0, "end": 280, "facts": ["a", "b"]},
                                         {"start": 280, "end": 700, "facts": ["c"]},
                                         {"start": 700, "end": 900, "facts": ["d"]}]}}}
    g = window_gt_atoms(video, 600.0, 1200.0)["1"]
    assert [(a.text, a.start, a.end) for a in g] == [("c", 0.0, 100.0), ("d", 100.0, 300.0)]


def test_pred_atoms_only_described_segments():
    segs = [{"label": "x", "start": 0.0, "end": 400.0, "description": "d1"},
            {"label": "x", "start": 400.0, "end": 600.0}]
    a = pred_atoms(segs, {"d1": ["f1", "f2"]})
    assert [(x.text, x.start, x.end) for x in a] == [("f1", 0.0, 400.0), ("f2", 0.0, 400.0)]


def test_direction_keys_overlap_and_coverage():
    from long_audio.eval.description.metrics import Atom
    v = Vocab()
    hyps = [Atom("h0", 0, 100), Atom("h1", 500, 600)]
    prems = [Atom("p0", 50, 150)]
    keys, hidx = direction_keys(hyps, prems, v)
    assert hidx.tolist() == [0]  # h1 does not overlap p0
    assert int(keys[0] >> 32) == v.ids["p0"] and int(keys[0] & 0xFFFFFFFF) == v.ids["h0"]
    assert covered(2, hidx, np.array([0.9])) == 1 and covered(2, hidx, np.array([0.1])) == 0


def test_f1_from_counts():
    m = f1_from_counts(rec_cov=2, gt_n=4, prec_sup=3, pred_n=3)
    assert m["desc_r"] == 0.5 and m["desc_p"] == 1.0 and m["desc_f1"] == pytest.approx(2 / 3)
    assert f1_from_counts(0, 4, 0, 0)["desc_f1"] == 0.0
