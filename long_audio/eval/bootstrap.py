# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Recording-level bootstrap CIs for the paper's micro-averaged metrics (fAcc, dF1).

Both metrics are ratios of counts summed over (recording, annotator pass), so a resample of recordings
(all passes of a recording kept together) recomputes them exactly from per-recording counts:
  fAcc = sum n_correct / sum n_frames               (eval_segmentation.json per_datapoint)
  dR   = sum recall_covered / sum gt_atoms           (eval_descriptions <cell>/<uid>/summary_facts.json)
  dP   = sum precision_supported / sum pred_atoms
  dF1  = 2 dP dR / (dP + dR)
Use the same resample indices for every cell of a dataset (``resample_indices``) so bands are comparable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COUNT_KEYS = ("n_correct", "n_frames", "r_cov", "r_den", "p_sup", "p_den")


def seg_counts(eval_segmentation_json: Path) -> dict[str, dict[str, float]]:
    """uid -> {n_correct, n_frames} summed over passes."""
    out: dict[str, dict[str, float]] = {}
    for dp in json.loads(Path(eval_segmentation_json).read_text())["per_datapoint"]:
        fa = dp["scores"]["frame_level_accuracy"]
        c = out.setdefault(dp["uid"], {"n_correct": 0.0, "n_frames": 0.0})
        c["n_correct"] += fa["n_correct"]
        c["n_frames"] += fa["n_frames"]
    return out


def desc_counts(desc_cell_dir: Path) -> dict[str, dict[str, float]]:
    """uid -> {r_cov, r_den, p_sup, p_den} summed over passes (dir holding <uid>/summary_facts.json)."""
    out = {}
    for f in sorted(Path(desc_cell_dir).glob("*/summary_facts.json")):
        passes = json.loads(f.read_text())["passes"].values()
        out[f.parent.name] = {"r_cov": sum(p["summary_recall_covered"] for p in passes),
                              "r_den": sum(p["gt_n_atoms"] for p in passes),
                              "p_sup": sum(p["summary_precision_supported"] for p in passes),
                              "p_den": sum(p["n_pred_atoms_for_precision_denom"] for p in passes)}
    return out


def counts_matrix(uids: list[str], seg: dict | None, desc: dict | None) -> np.ndarray:
    """(n_uids, 6) array in COUNT_KEYS order; missing parts are NaN."""
    m = np.full((len(uids), len(COUNT_KEYS)), np.nan)
    for i, u in enumerate(uids):
        if seg is not None and u in seg:
            m[i, 0:2] = seg[u]["n_correct"], seg[u]["n_frames"]
        if desc is not None and u in desc:
            m[i, 2:6] = desc[u]["r_cov"], desc[u]["r_den"], desc[u]["p_sup"], desc[u]["p_den"]
    return m


def metrics(m: np.ndarray) -> dict[str, np.ndarray]:
    """m: (..., n_uids, 6) -> fAcc, dR, dP, dF1 over the uid axis."""
    s = m.sum(axis=-2)
    facc = s[..., 0] / s[..., 1]
    dr, dp = s[..., 2] / s[..., 3], s[..., 4] / s[..., 5]
    return {"fAcc": facc, "dR": dr, "dP": dp, "dF1": 2 * dp * dr / (dp + dr)}


def resample_indices(n: int, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap(m: np.ndarray, idx: np.ndarray, alpha: float = 0.05) -> dict[str, tuple[float, float, float]]:
    """Point estimate and (alpha/2, 1 - alpha/2) percentile interval per metric."""
    point = metrics(m)
    boot = metrics(m[idx])
    return {k: (float(point[k]), float(np.nanpercentile(boot[k], 100 * alpha / 2)),
                float(np.nanpercentile(boot[k], 100 * (1 - alpha / 2)))) for k in point}
