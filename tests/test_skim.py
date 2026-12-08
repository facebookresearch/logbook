# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from long_audio.inference.models.base import ModelOutput
from long_audio.inference.skim import (
    chunk_clips,
    expand_segments_by_label,
    keep_msclap,
    keep_uniform,
    n_clips,
    read_skim_audio,
    skim_clips,
)


def test_keep_msclap_indexing_and_anchor():
    # dist[j] scores clip j+1; clip 0 always kept; indices >= n dropped.
    dist = np.array([0.1, 0.9, 0.2, 0.8])
    assert keep_msclap(dist, 0.5, n=5) == [0, 2, 4]
    assert keep_msclap(dist, 0.5, n=4) == [0, 2]
    assert keep_msclap(np.zeros(4), 0.5, n=5) == [0]


def test_keep_uniform():
    assert keep_uniform(10, 4) == [0, 4, 8]
    with pytest.raises(ValueError):
        keep_uniform(10, 0)


def test_n_clips():
    assert n_clips(70.0) == 10
    assert n_clips(70.5) == 11


def test_skim_clips_windows_and_partial_tail():
    clips = skim_clips([0, 3, 9], duration_s=66.0)
    assert [(c.win_start_s, c.win_end_s) for c in clips] == [(0, 21), (21, 63), (63, 66)]
    assert [(c.skim_start_s, c.skim_end_s) for c in clips] == [(0, 7), (7, 14), (14, 17)]
    with pytest.raises(ValueError):
        skim_clips([3], duration_s=66.0)


def test_chunk_clips_folds_sub_second_tail():
    clips = skim_clips([0, 1, 2], duration_s=14.5)  # last clip is 0.5 s
    chunks = chunk_clips(clips, chunk_clips=2)
    assert [len(c) for c in chunks] == [3]
    clips = skim_clips([0, 1, 2], duration_s=20.0)
    assert [len(c) for c in chunk_clips(clips, chunk_clips=2)] == [2, 1]


def test_expand_segments_by_label_plurality_and_descriptions():
    clips = skim_clips([0, 2, 5, 6], duration_s=56.0)  # windows 0-14, 14-35, 35-42, 42-56
    segs = [
        {"label": "a", "start": 0.0, "end": 10.0, "description": "A"},   # clip0 (7), clip1 (3)
        {"label": "b", "start": 10.0, "end": 16.0},                      # clip1 (4), clip2 (2)
        {"label": "a2", "start": 16.0, "end": 28.0, "description": "C"},  # clip2 (5), clip3 (7)
    ]
    out = expand_segments_by_label(segs, clips)
    # each clip takes its plurality label; its description is every distinct description overlapping it
    # (clip1 is labelled b but also overlaps "A"); consecutive clips with one label merge
    assert out == [
        {"label": "a", "start": 0.0, "end": 14.0, "description": "A"},
        {"label": "b", "start": 14.0, "end": 35.0, "description": "A"},
        {"label": "a2", "start": 35.0, "end": 56.0, "description": "C"},
    ]
    # any overlap counts (no > half requirement); no overlap -> uncovered
    assert expand_segments_by_label([{"label": "x", "start": 0.0, "end": 3.5}], clips[:1])[0]["label"] == "x"
    assert expand_segments_by_label([{"label": "x", "start": 30.0, "end": 31.0}], clips[:1]) == []


def _write_flac(path: Path, seconds: float, sr: int = 16000) -> np.ndarray:
    x = (np.arange(int(seconds * sr)) % 1000 / 1000.0).astype(np.float32)
    soundfile.write(str(path), x, sr, subtype="FLOAT", format="WAV")
    return x


def test_read_skim_audio_offsets(tmp_path):
    sr = 16000
    x = _write_flac(tmp_path / "a.wav", 40.0, sr)
    clips = skim_clips([0, 2], duration_s=30.0)
    got = read_skim_audio(tmp_path / "a.wav", clips, sr=sr, audio_offset_s=1.0)
    want = np.concatenate([x[1 * sr:8 * sr], x[15 * sr:22 * sr]])
    np.testing.assert_array_equal(got, want)


class _StubAdapter:
    name = "stub"

    def __init__(self, segment):
        self.calls = []
        self.segment = segment

    def generate(self, *a, **kw):
        audio_s = len(a[0]) / a[1] if len(a) == 3 else None  # e2e: (audio, sr, prompt)
        self.calls.append((audio_s, a[-1]))
        return ModelOutput(raw_text=json.dumps({"segments": [self.segment]}), raw_json=None, latency_s=0.1)


def _run(tmp_path, *, arch, time_unit, segment, captions_path=None):
    from long_audio.inference.schema import make_segmentation_schema
    from scripts.run_e2e import _dataset_config
    from scripts.run_skim import run_video

    item = SimpleNamespace(id="ego4d_u", subdir=Path("ego4d/u"), audio_path=tmp_path / "a.wav",
                           audio_offset_s=0.0, duration=1300.0)
    args = SimpleNamespace(chunk_clips=85, emit_description=True,
                           decoder="freeform", max_new_tokens=64, temperature=0.0)
    dcfg = _dataset_config("ego4d")
    schema = make_segmentation_schema(labels=dcfg["labels"], time_unit=time_unit, with_description=True)
    adapter = _StubAdapter(segment)
    out_dir = tmp_path / f"{arch}_{time_unit}" / "u"
    kw = dict(arch=arch, time_unit=time_unit, adapter=adapter, args=args, dcfg=dcfg,
              schema=schema, scores={}, captions_path=captions_path)
    row = run_video(item, {"mode": "uniform", "stride": 2}, out_dir, **kw)
    return row, adapter, out_dir, kw, item


def test_run_video_e2e_minute_writes_original_time_records(tmp_path):
    from scripts.run_skim import run_video

    _write_flac(tmp_path / "a.wav", 1300.0)
    seg = {"start": 0, "end": 1, "event": "leisure", "description": "d"}
    row, adapter, out_dir, kw, item = _run(tmp_path, arch="e2e", time_unit="minute", segment=seg)

    # 186 clips -> 93 kept (651 s skimmed) -> chunks of 85 + 8 clips.
    assert row["n_chunks"] == 2 and row["skim_s"] == pytest.approx(651.0)
    assert [round(d) for d, _ in adapter.calls] == [595, 56]
    assert "10 minutes long" in adapter.calls[0][1] and "1 minutes long" in adapter.calls[1][1]
    c0 = json.loads((out_dir / "chunk_00000.json").read_text())
    # Skimmed minute 0-1 = kept clips 0..8 (clip 8 is 4 s over the minute) ->
    # original windows of clips 0..8 = 0 .. 9*14 s.
    assert c0["segments_abs"] == [{"label": "leisure", "start": 0.0, "end": 126.0, "description": "d"}]
    assert c0["metadata"]["skim"]["segments_skim"][0]["end"] == 60.0
    s = json.loads((out_dir / "summary.json").read_text())
    assert s["audio_duration_s"] == 1300.0 and s["n_chunks_completed"] == 2
    assert s["config"]["skim"]["keep_fraction"] == pytest.approx(651 / 1300)

    # Resume: existing chunk records are reused, no new model calls.
    adapter.calls.clear()
    run_video(item, {"mode": "uniform", "stride": 2}, out_dir, **kw)
    assert adapter.calls == []


def test_run_video_e2e_second_states_true_length(tmp_path):
    _write_flac(tmp_path / "a.wav", 1300.0)
    seg = {"start": "00:00", "end": "00:20", "event": "leisure", "description": "d"}
    row, adapter, out_dir, _, _ = _run(tmp_path, arch="e2e", time_unit="second", segment=seg)
    assert "00:56 long (56s)" in adapter.calls[1][1]
    c1 = json.loads((out_dir / "chunk_00001.json").read_text())
    # Chunk 1 = kept clips 85..92 (original clips 170..184); skim 0-20 s covers
    # clips 85, 86 fully and 87 by 6 s -> original [1190, 1232).
    assert c1["segments_abs"] == [{"label": "leisure", "start": 1190.0, "end": 1232.0, "description": "d"}]


def test_run_video_cascade_retimes_captions(tmp_path):
    caps = tmp_path / "caps.jsonl"
    caps.write_text("".join(json.dumps({"start_s": 7.0 * k, "end_s": 7.0 * k + 7, "description": f"cap{k}"}) + "\n"
                            for k in range(186)))
    seg = {"start": "00:00", "end": "00:20", "event": "leisure", "description": "d"}
    row, adapter, out_dir, _, _ = _run(tmp_path, arch="cascade", time_unit="second", segment=seg,
                                       captions_path=caps)
    assert row["n_chunks"] == 2 and adapter.calls[0][0] is None
    prompt1 = adapter.calls[1][1]
    # Chunk 1 shows kept clips 170, 172, ... re-timed to chunk-relative skimmed time.
    assert "[00:00-00:07] cap170" in prompt1 and "[00:07-00:14] cap172" in prompt1
    assert "cap171" not in prompt1
    c1 = json.loads((out_dir / "chunk_00001.json").read_text())
    assert c1["segments_abs"][0]["start"] == 1190.0


def test_cell_dir_names():
    from scripts.run_skim import cell_dir

    root = Path("R")
    assert cell_dir(root, "e2e", "gemini", "minute", "unif4", "ego4d") == root / "e2e_gemini_skim_unif4/ego4d"
    assert cell_dir(root, "e2e", "gemini", "second", "msclapT0.3", "ego4d") == \
        root / "e2e_gemini_sec_skim_msclapT0.3/ego4d"
    assert cell_dir(root, "cascade", "gemini", "second", "unif1", "egolife") == \
        root / "cascB_gemini_sec_skim_unif1/cascA_af3-hf-7s/egolife"


def test_clip_captions_allows_only_sub_second_tail(tmp_path):
    from scripts.run_skim import clip_captions

    caps = tmp_path / "c.jsonl"
    caps.write_text("".join(json.dumps({"start_s": 7.0 * k, "end_s": 7.0 * k + 7, "description": f"c{k}"}) + "\n"
                            for k in range(3)))
    assert clip_captions(caps, 4, duration_s=21.5)[3] is None   # 0.5-s final clip dropped by Stage A
    with pytest.raises(FileNotFoundError):
        clip_captions(caps, 4, duration_s=24.0)                  # 3-s final clip must have a caption


def test_stretches_rules():
    from long_audio.inference.skim import stretches
    spans = [(30.0, 40.0), (180.0, 190.0), (450.0, 460.0)]  # the paper's nine-minute example
    assert stretches(spans, 540.0) == [(0.0, 180.0), (180.0, 450.0), (450.0, 540.0)]
    assert stretches(spans, 540.0, "midpoint") == [(0.0, 110.0), (110.0, 320.0), (320.0, 540.0)]
    assert stretches(spans, 540.0, "backward") == [(0.0, 40.0), (40.0, 190.0), (190.0, 540.0)]
    for rule in ("forward", "midpoint", "backward"):
        w = stretches(spans, 540.0, rule)
        assert all(a <= s and e <= b for (s, e), (a, b) in zip(spans, w))  # each stretch holds its own clip
