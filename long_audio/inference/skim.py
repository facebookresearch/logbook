# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Audio skimming: infer on a subset of 7-s clips, map predictions back.

Clip k is manifest time [7k, 7k+7) -- the MSCLAP score / 7-s Stage-A grid; the
final clip may be shorter. A skim keeps clip 0 plus a selection of later
clips:

* ``msclap``: clip j+1 is kept when its novelty ``dist[j]`` exceeds the
  threshold (same indexing as :mod:`long_audio.boundary.dynamic_cadence`:
  ``dist[j]`` scores clip j+1 against its history);
* ``uniform``: every ``stride``-th clip (0, stride, 2*stride, ...).

Kept clips are concatenated into a skimmed timeline (kept clip i occupies
skimmed [t_i, t_i + len_i)) and sliced into model chunks of ``chunk_clips``
whole clips. Each kept clip stands for the original window from its own start
to the next kept clip's start (the last one runs to the end of the recording).
Predictions come back in skimmed time; each skimmed clip takes the predicted
segment that covers more than half of it, and that segment's label (and
description) is painted over the clip's original window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import soundfile

CLIP_S: float = 7.0
CHUNK_CLIPS: int = 85  # 595 s of skimmed audio per model call
_MIN_CHUNK_S: float = 1.0  # same floor as long_audio.inference.chunking


@dataclass(frozen=True)
class SkimClip:
    """One kept clip: where its audio comes from and what it stands for."""

    clip: int            # original clip index
    src_start_s: float   # manifest time of the clip's audio
    src_end_s: float
    win_start_s: float   # original window this clip represents
    win_end_s: float
    skim_start_s: float  # position in the skimmed timeline
    skim_end_s: float


def n_clips(duration_s: float, clip_s: float = CLIP_S) -> int:
    """Number of (possibly partial) clips covering ``duration_s``."""
    return max(1, math.ceil(duration_s / clip_s - 1e-9))


def keep_msclap(dist: np.ndarray, threshold: float, n: int, *, run_length: int = 1,
                run_stride: int = 1) -> list[int]:
    """Clip 0 plus every clip j+1 with ``dist[j] > threshold``, below ``n``.

    With ``run_length`` > 1 each such event start s also keeps
    s + i * run_stride for i < run_length (consecutive clips for stride 1, one
    clip every 28 s for stride 4), stopping before the next event start.
    """
    if run_length < 1 or run_stride < 1:
        raise ValueError("run_length and run_stride must be >= 1")
    trig = np.flatnonzero(np.asarray(dist) > threshold) + 1
    starts = sorted({0} | {int(k) for k in trig if k < n})
    kept = set()
    for s, nxt in zip(starts, starts[1:] + [n]):
        kept.update(c for c in range(s, s + run_length * run_stride, run_stride) if c < nxt)
    return sorted(kept)


def keep_uniform(n: int, stride: int) -> list[int]:
    """Every ``stride``-th clip starting at clip 0."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    return list(range(0, n, stride))


EXTEND_RULES = ("forward", "midpoint", "backward")


def stretches(spans: list[tuple[float, float]], rec_end: float, rule: str = "forward") -> list[tuple[float, float]]:
    """Original stretch [win_start, win_end) each kept item stands for; ``spans`` = sorted (start, end) of the kept items.

    The stretches tile [0, rec_end) and each contains its own item.
    * ``forward`` (default): from the item's start to the next item's start (the first reaches back to 0);
    * ``midpoint``: to the middle of the gap between neighbouring items (nearest kept item);
    * ``backward``: from the previous item's end to the item's own end (the last reaches on to the end).
    """
    if rule not in EXTEND_RULES:
        raise ValueError(f"extend rule {rule!r} not in {EXTEND_RULES}")
    n = len(spans)
    if rule == "forward":
        cuts = [spans[k + 1][0] for k in range(n - 1)]
    elif rule == "midpoint":
        cuts = [(spans[k][1] + spans[k + 1][0]) / 2 for k in range(n - 1)]
    else:
        cuts = [spans[k][1] for k in range(n - 1)]
    edges = [0.0] + cuts + [rec_end]
    return [(edges[k], edges[k + 1]) for k in range(n)]


def skim_clips(kept: list[int], duration_s: float, clip_s: float = CLIP_S) -> list[SkimClip]:
    """Lay the kept clips out on the skimmed timeline."""
    kept = sorted(kept)
    if not kept or kept[0] != 0:
        raise ValueError("clip 0 must be kept")
    out: list[SkimClip] = []
    t = 0.0
    for i, k in enumerate(kept):
        s = k * clip_s
        e = min(s + clip_s, duration_s)
        if e <= s:
            raise ValueError(f"clip {k} starts at/after duration {duration_s}")
        win_end = kept[i + 1] * clip_s if i + 1 < len(kept) else duration_s
        out.append(SkimClip(k, s, e, s, win_end, t, t + (e - s)))
        t += e - s
    return out


def chunk_clips(clips: list[SkimClip], chunk_clips: int = CHUNK_CLIPS) -> list[list[SkimClip]]:
    """Slice the skimmed timeline into chunks of ``chunk_clips`` whole clips.

    A trailing chunk shorter than 1 s (a lone partial final clip) is folded
    into the previous chunk rather than sent to the model on its own.
    """
    chunks = [clips[i:i + chunk_clips] for i in range(0, len(clips), chunk_clips)]
    if len(chunks) > 1 and chunks[-1][-1].skim_end_s - chunks[-1][0].skim_start_s < _MIN_CHUNK_S:
        tail = chunks.pop()
        chunks[-1] = chunks[-1] + tail
    return chunks


def read_skim_audio(
    audio_path, clips: list[SkimClip], *, sr: int, audio_offset_s: float = 0.0,
) -> np.ndarray:
    """Concatenate the kept clips' audio (manifest time + ``audio_offset_s``)."""
    offset = int(round(audio_offset_s * sr))
    parts = []
    with soundfile.SoundFile(str(audio_path)) as f:
        if f.samplerate != sr or f.channels != 1:
            raise ValueError(f"{audio_path}: expected mono {sr} Hz, got {f.channels} ch {f.samplerate} Hz")
        for c in clips:
            start = offset + int(round(c.src_start_s * sr))
            stop = offset + int(round(c.src_end_s * sr))
            f.seek(start)
            x = f.read(stop - start, dtype="float32")
            if len(x) != stop - start:
                # a recording's last partial clip can end a few ms past the file (manifest duration +
                # audio offset); pad up to 0.1 s with silence, anything longer is an error
                if stop - start - len(x) > 0.1 * sr:
                    raise ValueError(f"{audio_path}: short read for clip {c.clip}")
                x = np.pad(x, (0, stop - start - len(x)))
            parts.append(x)
    return np.concatenate(parts)


def expand_segments_by_label(segments: list[dict], clips: list[SkimClip]) -> list[dict]:
    """Map skimmed-time segments onto original time (the one expansion rule for every system).

    ``segments`` are ``{label, start, end[, description]}`` in skimmed seconds (the timeline of
    ``clips[*].skim_*``); each kept clip stands for its original window ``[win_start_s, win_end_s)``.
    Each clip takes the LABEL with the most total overlap over all segments inside it
    (plurality of time, ties -> the label that appears first); a clip with no overlap at
    all is left uncovered. Its description is every distinct description of the segments
    overlapping it, in time order. Consecutive clips with the same label merge into one
    original-time segment whose description joins the clips' distinct descriptions.
    Robust to segments much finer than a clip (audio LLMs such as Qwen3-Omni cut a 10-s slot into
    1-4 s pieces at second-level output). The former per-segment rule (a clip takes the segment
    covering > half of it) was removed on 2026-12-01; for cascade outputs it gave the same labels.
    """
    runs: list[list] = []  # [label, start, end, [descriptions]]
    for c in clips:
        per_label: dict[str, float] = {}
        descs: list[str] = []
        for s in sorted(segments, key=lambda s: s["start"]):
            ov = min(c.skim_end_s, s["end"]) - max(c.skim_start_s, s["start"])
            if ov <= 0:
                continue
            per_label[s["label"]] = per_label.get(s["label"], 0.0) + ov
            d = s.get("description")
            if d and d not in descs:
                descs.append(d)
        if not per_label:
            continue
        label = max(per_label, key=lambda k: per_label[k])  # dict order = first appearance on ties
        if runs and runs[-1][0] == label and runs[-1][2] == c.win_start_s:
            runs[-1][2] = c.win_end_s
            runs[-1][3] += [d for d in descs if d not in runs[-1][3]]
        else:
            runs.append([label, c.win_start_s, c.win_end_s, descs])
    out = []
    for label, start, end, descs in runs:
        seg = {"label": label, "start": start, "end": end}
        if descs:
            seg["description"] = " ".join(descs)
        out.append(seg)
    return out
