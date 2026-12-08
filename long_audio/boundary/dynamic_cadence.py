# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""MSCLAP-triggered (dynamic) visual snapshot times.

Consumes the per-video novelty scores written by
``scripts/data/dump_msclap_boundary_scores.py`` (``{"uid", "dist": [...]}``,
one score per boundary between consecutive 7-s MSCLAP clips) and turns them
into snapshot times for the vision stream:

* one anchor snapshot at t=0 of every video;
* plus one snapshot per clip whose novelty exceeds a global raw cosine-distance
  threshold. ``dist[j]`` scores clip ``j+1`` (``[7(j+1), 7(j+2))``) against its
  history, and its value is only known once that clip has ended, so the
  snapshot lands at ``7(j+2) + latency`` (e.g. the 3rd window [14, 21) -> 21 s).

Scores are on the manifest grid (the dumper encodes from ``audio_offset_s``,
``meta.json`` ``"grid": "manifest"``), so clip k is manifest time
[7k, 7k+7) and no offset is applied here. Snapshots at or past ``duration`` are
dropped. Consecutive triggers are all kept.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CLIP_S: float = 7.0


def load_scores(scores_path: Path | str) -> dict[str, np.ndarray]:
    """Read ``scores.jsonl`` into ``{uid: dist}``; checks the sibling meta.json.

    Requires manifest-grid scores: files from the original raw-FLAC-grid dumper
    (no ``grid`` field) are rejected, since they are offset from manifest time
    by ``audio_offset_s``.
    """
    scores_path = Path(scores_path)
    meta = json.loads((scores_path.parent / "meta.json").read_text())
    if float(meta["stride_s"]) != CLIP_S:
        raise ValueError(f"{scores_path}: stride_s={meta['stride_s']}, expected {CLIP_S}")
    if meta.get("grid") != "manifest":
        raise ValueError(f"{scores_path}: not manifest-grid scores (meta grid={meta.get('grid')!r}); "
                         "re-dump with scripts/data/dump_msclap_boundary_scores.py")
    out: dict[str, np.ndarray] = {}
    for line in scores_path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["uid"]] = np.asarray(row["dist"], dtype=np.float64)
    return out


def snapshot_times(
    dist: np.ndarray,
    *,
    threshold: float,
    duration_s: float,
    latency_s: float = 0.0,
    clip_s: float = CLIP_S,
) -> list[float]:
    """Sorted manifest-time snapshot times: anchor at 0 plus threshold triggers."""
    if latency_s < 0:
        raise ValueError("latency_s must be >= 0")
    trig = clip_s * (np.flatnonzero(np.asarray(dist) > threshold) + 2) + latency_s
    times = {0.0} | {float(t) for t in trig if 0.0 < t < duration_s}
    return sorted(times)


def select_rows(rows: list[dict], times: list[float], *, max_lag_s: float = 1.0) -> list[dict]:
    """Map each snapshot time to the first visual row at or after it.

    ``rows`` are 1-s visual-caption rows (``t_s`` or ``start_s``). A time with
    no row within ``max_lag_s`` (e.g. a dropped gap frame) yields no snapshot.
    Returns unique rows sorted by time.
    """
    def row_t(r):
        return float(r["t_s"] if "t_s" in r else r["start_s"])

    ordered = sorted(rows, key=row_t)
    ts = np.array([row_t(r) for r in ordered])
    picked: dict[int, dict] = {}
    for t in times:
        i = int(np.searchsorted(ts, t - 1e-6))
        if i < len(ts) and ts[i] - t <= max_lag_s + 1e-6:
            picked.setdefault(i, ordered[i])
    return [picked[i] for i in sorted(picked)]


def cell_suffix(threshold: float, latency_s: float) -> str:
    """Output-cell tag for a dynamic run, e.g. ``dynT0.5L0s``."""
    if not (math.isfinite(threshold) and math.isfinite(latency_s)):
        raise ValueError("threshold and latency must be finite")
    return f"dynT{threshold:g}L{latency_s:g}s"
