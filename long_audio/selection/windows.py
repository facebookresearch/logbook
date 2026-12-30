# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Per-window inputs for caption selection.

A window is one cascade Stage-B input: the Stage-A captions whose start falls in
[600 w, 600 (w+1)) (same grouping as ``inference.cascade._window_descriptions``),
re-expressed in window-relative seconds, plus each annotator pass's GT actions
clipped to the window (also window-relative) for the reward. The last window ends
with the recording, so captions that start at or after the recording end are left
out.

``budget(n)`` is the number of captions a selector may keep: 6.25 % of the
window's captions (4 of 60 for a full 10-min window), at least 1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

WINDOW_S: float = 600.0
BUDGET_FRAC: float = 0.0625


def budget(n_captions: int, frac: float = BUDGET_FRAC) -> int:
    """Captions to keep in a window with ``n_captions`` captions."""
    return max(1, round(n_captions * frac))


def load_captions(path: Path | str) -> list[dict]:
    """Stage-A ``<model>.descriptions.jsonl`` -> [{start_s, end_s, description}] sorted by start."""
    caps = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            caps.append({"start_s": float(d["start_s"]), "end_s": float(d["end_s"]),
                         "description": d["description"]})
    return sorted(caps, key=lambda c: c["start_s"])


def clip_actions(actions: list[dict], w0: float, w1: float) -> list[dict]:
    """GT actions overlapping [w0, w1), clipped and shifted to window-relative time."""
    out = []
    for a in sorted(actions, key=lambda a: float(a["start"])):
        s, e = max(float(a["start"]), w0), min(float(a["end"]), w1)
        if e > s:
            out.append({"start": s - w0, "end": e - w0, "event": a["event"]})
    return out


def build_windows(uid: str, dataset: str, captions: list[dict], duration_s: float,
                  passes: dict[str, list[dict]], window_s: float = WINDOW_S) -> list[dict]:
    """All non-empty windows of one recording.

    ``passes``: {pass: GT actions in recording time}. A pass whose GT does not reach
    into a window is left out of that window.
    """
    out = []
    for w in range(math.ceil(duration_s / window_s)):
        w0, w1 = w * window_s, min((w + 1) * window_s, duration_s)
        caps = [{"start_s": c["start_s"] - w0, "end_s": min(c["end_s"], w1) - w0, "description": c["description"]}
                for c in captions if w0 <= c["start_s"] < w1]
        if not caps:
            continue
        gt = {p: g for p, acts in passes.items() if (g := clip_actions(acts, w0, w1))}
        if not gt:
            continue
        out.append({
            "window_id": f"{dataset}/{uid}/{w}", "dataset": dataset, "uid": uid, "window_idx": w,
            "start_s": w0, "end_s": w1, "duration_s": w1 - w0,
            "captions": caps, "budget": budget(len(caps)), "gt": gt,
        })
    return out


def read_windows(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
