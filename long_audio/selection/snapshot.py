# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Learned visual-snapshot timing (cascade, Gemma4-31B Stage B, minute-level output).

Same prompt as the ``cascB_gemma4-31b_viz_*`` cells (run_cascade.py --visual-descriptions-path): one
10-min window = all its AF3 10-s audio captions plus the Florence-2 captions of the snapshot frames,
merged in time order in one ``# Captions`` block; a frame caption covers [t, t + 1 s) (the 1-s stride
of the eval-time Florence table). Causal trigger rule: the selector scores 10-s audio chunk j from
chunks 0..j; triggering at j takes the frame at t = 10 * (j + 1) s into the window -- the first frame
AFTER chunk j, never inside it. Triggers are restricted to j <= n - 2 so every snapshot falls inside
its window (the cascade windower assigns a description to the window containing its start).
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import json_repair

from long_audio.inference.prompt import ChunkContext, render_prompt_from_descriptions
from long_audio.inference.schema import parse_segments
from long_audio.selection.scorer import dataset_labels

FRAME_S = 1.0  # rendered span of one frame caption (matches the 1-s Florence stride used at eval)
DATASET_NAMES = {"ego4d": "Ego4D", "egolife": "EgoLife"}


def scaled_k(k_full: int, n: int, n_full: int = 60) -> int:
    """Snapshots for an n-chunk window given the full-window count (>= 1, <= n - 1 trigger slots)."""
    return min(max(1, n - 1), max(1, round(k_full * n / n_full)))


def uniform_triggers(n: int, k: int) -> list[int]:
    """Evenly spaced trigger chunks inside the window (fixed-cadence reference)."""
    return sorted({min(n - 2, max(0, round((i + 1) * n / (k + 1)) - 1)) for i in range(k)})


def snapshot_times(window: dict, triggers: list[int]) -> list[float]:
    """Window-relative frame times for the triggered chunks: the frame right after each chunk."""
    caps = window["captions"]
    return [caps[j]["end_s"] for j in sorted(triggers)]


class FrameCaptions:
    """Florence-2 captions of one dataset: frame at-or-after t (run_cascade's select_rows rule)."""

    def __init__(self, captions_path: Path | str):
        self.by_uid: dict[str, tuple[list[float], list[str]]] = {}
        rows: dict[str, list[tuple[float, str]]] = {}
        with open(captions_path) as f:
            for line in f:
                r = json.loads(line)
                cap = (r.get("caption") or "").strip()
                if r.get("gap") or not cap:
                    continue
                rows.setdefault(r["uid"], []).append((float(r["t_s"]), cap))
        for uid, rs in rows.items():
            rs.sort()
            self.by_uid[uid] = ([t for t, _ in rs], [c for _, c in rs])

    def at_or_after(self, uid: str, t: float) -> tuple[float, str] | None:
        ts, caps = self.by_uid.get(uid, ([], []))
        i = bisect.bisect_left(ts, t - 1e-6)
        return (ts[i], caps[i]) if i < len(ts) else None


def snapshot_prompt(window: dict, triggers: list[int], frames: FrameCaptions) -> str:
    """The cascade Stage-B prompt for one window with snapshots at the triggered chunks."""
    labels, hints = dataset_labels(window["dataset"])
    ws = window["start_s"]
    descs = [{"start_s": ws + c["start_s"], "end_s": ws + c["end_s"], "description": c["description"]}
             for c in window["captions"]]
    for t in snapshot_times(window, triggers):
        hit = frames.at_or_after(window["uid"], ws + t)
        if hit is not None and hit[0] < ws + window["duration_s"]:
            descs.append({"start_s": hit[0], "end_s": hit[0] + FRAME_S, "description": hit[1]})
    descs.sort(key=lambda d: (float(d["start_s"]), float(d["end_s"])))
    ctx = ChunkContext(chunk_index=window["window_idx"], n_chunks=window.get("n_windows", window["window_idx"] + 1),
                       chunk_start_wallclock_s=ws, chunk_end_wallclock_s=max(d["end_s"] for d in descs),
                       t0_iso="1970-01-01T00:00:00Z", dataset_name=DATASET_NAMES[window["dataset"]])
    return render_prompt_from_descriptions(ctx, descs, labels, label_hints=hints, time_unit="minute",
                                           with_description=True)


def parse_window(raw_text: str, window: dict) -> list[dict]:
    """Minute-level answer -> window-relative segments (as run_cascade: chunk-local times)."""
    labels, _ = dataset_labels(window["dataset"])
    raw = json_repair.loads(raw_text) if raw_text else None
    segs = parse_segments(raw, chunk_start_s=0.0, labels=labels, time_unit="minute") if raw else []
    dur = window["duration_s"]
    out = []
    for s in segs:
        a, b = max(0.0, s["start"]), min(dur, s["end"])
        if b > a:
            out.append({**s, "start": a, "end": b})
    return out
