# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Score a selected caption subset of one window (skim format, like the skim baselines).

The selected captions are laid back to back on a skimmed timeline (caption i occupies
skimmed [t_i, t_i + len_i)) and rendered with the unchanged cascade Stage-B prompt
(``render_prompt_from_descriptions``). The frozen text LLM answers in second-level
MM:SS on that timeline; ``skim.expand_segments_by_label`` maps its segments back: each selected
caption stands for the window from its own start to the next selected caption's start
(the first one from the window start, the last one to the window end). The reward is
frame accuracy of the expanded segments against each pass's window GT (mean over
passes); uncovered time counts as wrong (eval's pred-missing convention).
"""

from __future__ import annotations

import json_repair

from long_audio.eval.metrics import frame_level_accuracy
from long_audio.eval.segmentation.aggregate import actions_to_eval_events, clip_predictions
from long_audio.inference.prompt import ChunkContext, render_prompt_from_descriptions
from long_audio.inference.schema import parse_segments
from long_audio.inference.skim import SkimClip, expand_segments_by_label


def dataset_labels(dataset: str) -> tuple[tuple[str, ...], dict[str, str]]:
    if dataset == "ego4d":
        from long_audio.datasets.ego4d.schema import ATUS_HINTS, ATUS_LABELS
        return ATUS_LABELS, ATUS_HINTS
    if dataset == "egolife":
        from long_audio.datasets.egolife.schema import EGOLIFE_HINTS, EGOLIFE_LABELS
        return EGOLIFE_LABELS, EGOLIFE_HINTS
    raise ValueError(dataset)


def selection_clips(window: dict, selected: list[int]) -> list[SkimClip]:
    """Skimmed-timeline layout of the selected captions (window-relative seconds)."""
    caps = window["captions"]
    sel = sorted(set(selected))
    if not sel or sel[0] < 0 or sel[-1] >= len(caps):
        raise ValueError(f"bad selection {selected} for {len(caps)} captions")
    out, t = [], 0.0
    for k, i in enumerate(sel):
        c = caps[i]
        win_start = 0.0 if k == 0 else c["start_s"]
        win_end = caps[sel[k + 1]]["start_s"] if k + 1 < len(sel) else window["duration_s"]
        length = c["end_s"] - c["start_s"]
        out.append(SkimClip(i, c["start_s"], c["end_s"], win_start, win_end, t, t + length))
        t += length
    return out


def build_prompt(window: dict, selected: list[int], *, time_unit: str = "second",
                 with_description: bool = False) -> tuple[str, list[SkimClip]]:
    """Unchanged Stage-B prompt over the selected captions, re-timed back to back."""
    labels, hints = dataset_labels(window["dataset"])
    clips = selection_clips(window, selected)
    descs = [{"start_s": c.skim_start_s, "end_s": c.skim_end_s,
              "description": window["captions"][c.clip]["description"]} for c in clips]
    ctx = ChunkContext(chunk_index=0, n_chunks=1, chunk_start_wallclock_s=0.0,
                       chunk_end_wallclock_s=clips[-1].skim_end_s,
                       t0_iso="1970-01-01T00:00:00Z",
                       dataset_name={"ego4d": "Ego4D", "egolife": "EgoLife"}[window["dataset"]])
    prompt = render_prompt_from_descriptions(ctx, descs, labels, label_hints=hints, time_unit=time_unit,
                                             with_description=with_description)
    return prompt, clips


def parse_and_expand(raw_text: str, window: dict, clips: list[SkimClip], *,
                     time_unit: str = "second") -> list[dict]:
    """LLM answer (skimmed time) -> window-relative segments via the skim expansion rule."""
    labels, _ = dataset_labels(window["dataset"])
    raw = json_repair.loads(raw_text) if raw_text else None
    segs = parse_segments(raw, chunk_start_s=0.0, labels=labels, time_unit=time_unit) if raw else []
    return expand_segments_by_label(segs, clips)


def frame_accuracy_reward(segments: list[dict], window: dict) -> float:
    """Mean over annotator passes of 1-s frame accuracy on the window."""
    accs = []
    for acts in window["gt"].values():
        gt = actions_to_eval_events(acts)
        dur = max(e["end"] for e in gt)
        pred = clip_predictions([{"label": s["label"], "start": s["start"], "end": s["end"]} for s in segments], dur)
        accs.append(frame_level_accuracy(pred, gt, 1.0, duration_s=dur)["overall_accuracy"])
    return sum(accs) / len(accs)


def score_selection(raw_text: str, window: dict, clips: list[SkimClip], *, time_unit: str = "second") -> dict:
    segments = parse_and_expand(raw_text, window, clips, time_unit=time_unit)
    return {"reward": frame_accuracy_reward(segments, window), "segments": segments}
