# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""E2E (audio LLM) side of caption selection: skimmed audio in, expanded segments out.

Same skim format as the cascade (long_audio.selection.scorer), with audio instead of
captions: the kept 10-s caption spans' audio is concatenated back to back, the
unchanged E2E chunk prompt (``render_chunk_prompt``, as scripts/run_skim.py e2e) is
rendered for the skimmed span [s0, s1), the model's answer is parsed with
``make_chunk_record`` and expanded back with ``expand_segments_by_label`` (label majority
per 10-s slot: Qwen's second-level output cuts slots into 1-4 s pieces).
"""

from __future__ import annotations

from long_audio.inference.chunk_runner import ChunkPlan, make_chunk_record, render_chunk_prompt
from long_audio.inference.prompt import ChunkContext
from long_audio.inference.skim import SkimClip, expand_segments_by_label
from long_audio.selection.scorer import dataset_labels, selection_clips

SR = 16000
DATASET_NAMES = {"ego4d": "Ego4D", "egolife": "EgoLife"}


def skim_plan(dataset: str, s0: float, s1: float, chunk_index: int = 0, n_chunks: int = 1) -> ChunkPlan:
    """Chunk plan over the skimmed span [s0, s1) (seconds on the skimmed timeline)."""
    return ChunkPlan(
        chunk_id=f"chunk_{chunk_index:05d}", chunk_index=chunk_index, n_chunks=n_chunks,
        chunk_start_s=s0, chunk_end_s=s1, start_sample=-1, stop_sample=-1,
        ctx=ChunkContext(chunk_index=chunk_index, n_chunks=n_chunks, chunk_start_wallclock_s=s0,
                         chunk_end_wallclock_s=s1, t0_iso="1970-01-01T00:00:00Z",
                         dataset_name=DATASET_NAMES[dataset]))


def e2e_prompt(dataset: str, plan: ChunkPlan, time_unit: str = "second") -> str:
    labels, hints = dataset_labels(dataset)
    return render_chunk_prompt(plan, labels=labels, label_hints=hints, time_unit=time_unit, with_description=True)


def parse_expand(raw_text: str, dataset: str, plan: ChunkPlan, clips: list[SkimClip], *,
                 prompt: str = "", time_unit: str = "second") -> list[dict]:
    """Model answer (skimmed time, plan span) -> segments on the clips' window timeline."""
    labels, _ = dataset_labels(dataset)
    rec = make_chunk_record(plan, decoder="freeform", prompt=prompt, raw_text=raw_text or "", raw_json=None,
                            latency_s=None, metadata={}, labels=labels, time_unit=time_unit)
    return expand_segments_by_label(rec.segments_abs, clips)


def window_subset_clips(window: dict, subset: list[int]) -> tuple[list[SkimClip], list[SkimClip]]:
    """(window-relative clips for expansion, the same clips with src in manifest time for audio)."""
    rel = selection_clips(window, subset)
    ws = window["start_s"]
    src = [SkimClip(c.clip, c.src_start_s + ws, c.src_end_s + ws, c.win_start_s, c.win_end_s,
                    c.skim_start_s, c.skim_end_s) for c in rel]
    return rel, src
