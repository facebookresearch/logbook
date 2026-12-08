# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Oracle "boundaries" from the GT labels, in the same form as MSCLAP triggers.

An oracle knows where the GT label changes. A change at time c starts a new
event inside 7-s clip m = floor(c / 7) (the start of the recording is an event
starting in clip 0). To reuse the MSCLAP code paths unchanged, the oracle is
written as a novelty score on the manifest 7-s grid: ``dist[m - 1] = 1`` (dist[j]
scores clip j+1, so clip m is the "novel" clip), 0 elsewhere. Thresholded at 0.5
this behaves exactly like a perfect MSCLAP detector:

* snapshots (dynamic_cadence.snapshot_times) fire at 7(m + 1), when the clip in
  which the event starts has ended -- 0-7 s after the change;
* skims (skim.keep_msclap) keep clip m, the clip where the event starts.

``oracle_snapshot_times`` adds n-1 further snapshots every ``gap_s`` after each
event's first snapshot (stopping at the next change), for budget curves.
"""

from __future__ import annotations

import math

import numpy as np

CLIP_S: float = 7.0


def gt_change_times(actions: list[dict]) -> list[float]:
    """Times where the GT label changes (equal-label neighbours merged)."""
    ev = sorted(actions, key=lambda a: float(a["start"]))
    return [float(b["start"]) for a, b in zip(ev, ev[1:]) if a["event"] != b["event"]]


def event_start_clips(changes: list[float], n_clips: int, clip_s: float = CLIP_S) -> list[int]:
    """Clip index in which each change's new event starts (floor(c / clip_s)), in range."""
    return sorted({int(math.floor(c / clip_s)) for c in changes} & set(range(1, n_clips)))


def oracle_dist(changes: list[float], n_clips: int, clip_s: float = CLIP_S) -> np.ndarray:
    """MSCLAP-format oracle novelty (len n_clips - 1): 1 where clip j+1 starts an event."""
    dist = np.zeros(max(n_clips - 1, 0))
    for m in event_start_clips(changes, n_clips, clip_s):
        dist[m - 1] = 1.0
    return dist


def oracle_snapshot_times(
    changes: list[float], duration_s: float, *, n: int, gap_s: float = 30.0, clip_s: float = CLIP_S,
) -> list[float]:
    """Snapshot times for the n-frame oracle.

    Events: the recording start (first snapshot at t=0, the usual anchor) and each
    GT change c (first snapshot at 7(floor(c/7) + 1), the perfect-MSCLAP firing
    time). Each event then gets up to n-1 more snapshots every ``gap_s``, as long
    as they fall before the next change and before ``duration_s``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    changes = sorted(changes)
    starts = [(0.0, changes[0] if changes else duration_s)]
    for i, c in enumerate(changes):
        nxt = changes[i + 1] if i + 1 < len(changes) else duration_s
        starts.append((clip_s * (math.floor(c / clip_s) + 1), nxt))
    times = set()
    for first, until in starts:
        for k in range(n):
            t = first + k * gap_s
            if t < min(until, duration_s) or (k == 0 and t < duration_s):
                times.add(round(t, 6))
            else:
                break
    return sorted(times)
