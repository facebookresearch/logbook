# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Audio skimming for E2E and cascade: infer on kept 7-s clips, map back.

For each skim setting, keeps a subset of 7-s clips (see
:mod:`long_audio.inference.skim`), lays them out on a skimmed timeline, and
runs the unchanged prompt on 85-clip (595-s) chunks of it:

* ``e2e``: the kept clips' audio, concatenated (audio-only);
* ``cascade``: the kept clips' 7-s Stage-A captions, re-timed onto the
  skimmed timeline, through a text LLM (Stage B).

Chunk records store ``segments_abs`` already expanded back to manifest time,
so ``scripts/eval_segmentation.py`` / ``scripts/eval_descriptions.py`` score
the cells unchanged; the raw skimmed-time segments and the chunk's kept clips
are kept under ``metadata["skim"]``.

Settings (all run in one invocation; the model is loaded once):
  --skim-msclap SCORES --skim-thresholds T [T ...]   -> ..._skim_msclapT<T>
  --skim-uniform-strides N [N ...]                   -> ..._skim_unif<N>
  --time-unit minute second                          -> <model> / <model>_sec
(unif<N> keeps every N-th clip: 2/4/8/16 = 50/25/12.5/6.25 %; unif1 keeps all.)
Runs per event (threshold settings): --skim-run-lengths N [N ...] keeps each event's
start clip plus the next N-1 kept clips, --skim-run-stride K spaces them K clips apart
(1 = consecutive, 4 = one clip every 28 s), stopping before the next event.
--skim-label names the score source, e.g. ``oracle-change`` with
scripts/data/make_oracle_scores.py scores at T=0.5 -> ..._skim_oracle-change-n4 /
..._skim_oracle-change-gap28-n4.

Cells: e2e_<model>[_sec]_skim_<setting>/<dataset>/<uid>/ and
cascB_<model>[_sec]_skim_<setting>/cascA_<describe>-7s/<dataset>/<uid>/, each
with run_index.json recording the cell's ``keep_fraction`` (skimmed seconds /
original seconds).

Usage:
    # cascade (Stage A = 7-s AF3 captions; GOOGLE_API_KEY set)
    envs/bin/python scripts/run_skim.py cascade gemini \\
        --dataset ego4d --split test --eval-set \\
        --model-id gemini-3.5-flash \\
        --stage-a-root runs/logbook-v1-20261019T212519Z/stageA_7s/cascA_af3-hf/ego4d \\
        --time-unit minute second --decoder freeform --emit-description \\
        --skim-msclap runs/logbook-v1-20261019T212519Z/msclap_scores/ego4d/scores.jsonl \\
        --skim-thresholds 0.3 0.4 0.5 0.6 0.7 --skim-uniform-strides 1 2 4 8 16 \\
        --output-root runs/logbook-v1-20261019T212519Z
    # e2e (audio-only): same flags with `e2e gemini` and no --stage-a-root.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from long_audio.boundary.dynamic_cadence import load_scores
from long_audio.inference.chunk_runner import (
    ChunkPlan,
    RunSummary,
    make_chunk_record,
    render_chunk_prompt,
    write_chunk_record,
)
from long_audio.inference.describe import load_descriptions
from long_audio.inference.prompt import ChunkContext, render_prompt_from_descriptions
from long_audio.inference.schema import make_segmentation_schema
from long_audio.inference.skim import (
    CHUNK_CLIPS,
    CLIP_S,
    chunk_clips,
    expand_segments_by_label,
    keep_msclap,
    keep_uniform,
    n_clips,
    read_skim_audio,
    skim_clips,
)
from scripts.run_e2e import MODELS, _dataset_config, _load_dataset, load_adapter

SR = 16000


def _settings(args) -> list[tuple[str, dict]]:
    """[(cell suffix, skim spec)] for every requested skim setting."""
    out = []
    stride = args.skim_run_stride
    for t in args.skim_thresholds or []:
        for rl in args.skim_run_lengths:
            if args.skim_label == "msclap" and rl == 1 and stride == 1:
                suffix = f"msclapT{t:g}"  # original cell names
            else:
                suffix = args.skim_label + (f"T{t:g}" if args.skim_label == "msclap" else "")
                suffix += (f"-gap{CLIP_S * stride:g}" if stride > 1 else "") + f"-n{rl}"
            out.append((suffix, {"mode": "msclap", "threshold": t, "run_length": rl, "run_stride": stride,
                                 "label": args.skim_label}))
    for n in args.skim_uniform_strides or []:
        out.append((f"unif{n}", {"mode": "uniform", "stride": n}))
    return out


def cell_dir(output_root: Path, arch: str, model: str, time_unit: str, suffix: str,
             dataset: str, describe_model: str = "af3-hf") -> Path:
    """Cell directory, e.g. e2e_gemini_sec_skim_unif4/ego4d."""
    label = f"{model}{'_sec' if time_unit == 'second' else ''}_skim_{suffix}"
    if arch == "e2e":
        return output_root / f"e2e_{label}" / dataset
    return output_root / f"cascB_{label}" / f"cascA_{describe_model}-7s" / dataset


def _kept(spec: dict, uid: str, n: int, scores: dict) -> list[int]:
    if spec["mode"] == "uniform":
        return keep_uniform(n, spec["stride"])
    return keep_msclap(scores[uid], spec["threshold"], n, run_length=spec.get("run_length", 1),
                       run_stride=spec.get("run_stride", 1))


def _load_done_chunk(path: Path, n_chunks: int) -> dict | None:
    """A previously written chunk record, if it parses and matches the plan."""
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return rec if rec.get("n_chunks") == n_chunks else None


def clip_captions(descriptions_path: Path, n: int, duration_s: float) -> list[dict | None]:
    """7-s Stage-A captions indexed by clip (caption k covers [7k, 7k+7)).

    Stage A drops a trailing piece shorter than 1 s (inference.chunking), so
    the final clip may have no caption (None); any other gap is an error.
    """
    by_clip = {int(round(float(d["start_s"]) / CLIP_S)): d for d in load_descriptions(descriptions_path)}
    missing = [k for k in range(n) if k not in by_clip]
    if missing and (missing != [n - 1] or duration_s - (n - 1) * CLIP_S >= 1.0):
        raise FileNotFoundError(f"{descriptions_path}: no caption for {len(missing)} clips, e.g. {missing[:3]}")
    return [by_clip.get(k) for k in range(n)]


def run_video(item, spec: dict, out_dir: Path, *, arch: str, time_unit: str, adapter, args,
              dcfg, schema, scores, captions_path: Path | None = None) -> dict:
    """Skim one video under ``spec`` and write its chunk records + summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = item.subdir.name
    duration_s = float(item.duration)
    n = n_clips(duration_s)
    kept = _kept(spec, uid, n, scores)
    clips = skim_clips(kept, duration_s)
    chunks = chunk_clips(clips, args.chunk_clips)
    skim_s = clips[-1].skim_end_s
    captions = clip_captions(captions_path, n, duration_s) if arch == "cascade" else None

    records, total_inference_s = [], 0.0
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()
    for ci, cc in enumerate(chunks):
        chunk_id = f"chunk_{ci:05d}"
        done = _load_done_chunk(out_dir / f"{chunk_id}.json", len(chunks))
        if done is not None:
            records.append(done)
            continue
        s0, s1 = cc[0].skim_start_s, cc[-1].skim_end_s
        # Prompt + parse in skimmed time: the model only ever sees the kept
        # clips back to back, so the chunk it is told about is s1 - s0 long.
        plan = ChunkPlan(
            chunk_id=chunk_id, chunk_index=ci, n_chunks=len(chunks),
            chunk_start_s=s0, chunk_end_s=s1, start_sample=-1, stop_sample=-1,
            ctx=ChunkContext(
                chunk_index=ci, n_chunks=len(chunks),
                chunk_start_wallclock_s=s0, chunk_end_wallclock_s=s1,
                t0_iso=dcfg["t0_iso"], dataset_name=dcfg["dataset_name"],
            ),
        )
        if arch == "e2e":
            audio = read_skim_audio(item.audio_path, cc, sr=SR, audio_offset_s=float(item.audio_offset_s))
            prompt = render_chunk_prompt(
                plan, labels=dcfg["labels"], label_hints=dcfg["label_hints"],
                time_unit=time_unit, with_description=args.emit_description,
            )
            out = adapter.generate(
                audio, SR, prompt, schema=schema, decoder=args.decoder,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            )
        else:
            descs = [{**captions[c.clip], "start_s": c.skim_start_s, "end_s": c.skim_end_s}
                     for c in cc if captions[c.clip] is not None]
            prompt = render_prompt_from_descriptions(
                plan.ctx, descs, dcfg["labels"], label_hints=dcfg["label_hints"],
                time_unit=time_unit, with_description=args.emit_description,
            )
            out = adapter.generate(
                prompt, schema=schema, decoder=args.decoder,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            )
        total_inference_s += out.latency_s or 0.0
        rec = make_chunk_record(
            plan, decoder=args.decoder, prompt=prompt,
            raw_text=out.raw_text, raw_json=out.raw_json,
            latency_s=out.latency_s, metadata=out.metadata,
            labels=dcfg["labels"], time_unit=time_unit,
            thinking_trace=out.thinking_trace,
        )
        # Re-anchor the record in original (manifest) time for the evals.
        rec.metadata["skim"] = {
            **spec,
            "skim_start_s": s0, "skim_end_s": s1,
            "clips": [c.clip for c in cc],
            "segments_skim": rec.segments_abs,
        }
        rec.segments_abs = expand_segments_by_label(rec.segments_abs, cc)
        rec.n_segments = len(rec.segments_abs)
        rec.chunk_start_s, rec.chunk_end_s = cc[0].win_start_s, cc[-1].win_end_s
        write_chunk_record(rec, output_dir=out_dir)
        records.append(asdict(rec))
        print(f"    {chunk_id} {ci + 1}/{len(chunks)} skim={s1 - s0:.0f}s "
              f"latency={out.latency_s or 0.0:.1f}s segs={rec.n_segments}", flush=True)

    wall_s = time.time() - t0
    n_with = sum(1 for r in records if r["n_segments"] > 0)
    summary = RunSummary(
        audio_path=str(item.audio_path), output_dir=str(out_dir),
        model_name=adapter.name, decoder=args.decoder,
        chunk_minutes=args.chunk_clips * CLIP_S / 60, n_chunks=len(chunks),
        n_chunks_completed=len(records),
        n_segments_total=sum(r["n_segments"] for r in records),
        audio_duration_s=duration_s,  # eval timeline = original recording
        total_inference_s=total_inference_s,
        rt_factor=duration_s / wall_s if wall_s else 0.0,
        started_at=started_at,
        ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config={
            "arch": arch,
            "skim": {**spec, "n_clips": n, "n_kept": len(kept),
                     "skim_s": skim_s, "keep_fraction": skim_s / duration_s,
                     "chunk_clips": args.chunk_clips},
            "decoder": args.decoder, "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature, "time_unit": time_unit,
            "dataset_name": dcfg["dataset_name"], "sample_rate": SR,
            "audio_offset_s": float(item.audio_offset_s),
            "audio_window_s": duration_s,
            "descriptions_path": str(captions_path) if captions_path else None,
        },
        chunk_files=[str(out_dir / f"chunk_{i:05d}.json") for i in range(len(records))],
        parse_stats={
            "chunks_with_segments": n_with,
            "chunks_with_zero_segments": len(records) - n_with,
            "timestamp_readability": n_with / max(1, len(records)),
        },
    )
    (out_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
    return {"duration": duration_s, "skim_s": skim_s, "n_chunks": len(chunks),
            "n_segments": summary.n_segments_total}


def _run_video_with_retry(item, spec, out_dir, max_retries: int = 3, **kw) -> dict | None:
    """Per-uid retry with exponential backoff (as run_e2e); None = DROP."""
    for attempt in range(1, max_retries + 1):
        try:
            return run_video(item, spec, out_dir, **kw)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:  # noqa: BLE001 transient API / network errors
            wait = min(60 * (2 ** (attempt - 1)), 300)
            print(f"  WARN {item.id} attempt {attempt}/{max_retries} failed: "
                  f"{type(e).__name__}: {e}", flush=True)
            if attempt < max_retries:
                time.sleep(wait)
    print(f"  DROP {item.id} after {max_retries} attempts", flush=True)
    return None


def _load_model(args):
    if args.arch == "e2e":
        return load_adapter(args.model, model_id=args.model_id)
    from scripts.run_cascade import TEXT_MODELS, _load
    return _load(TEXT_MODELS, args.model, args.model_id)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("arch", choices=["e2e", "cascade"])
    p.add_argument("model", help="E2E: run_e2e MODELS key; cascade: run_cascade TEXT_MODELS key.")
    p.add_argument("--dataset", choices=["ego4d", "egolife"], required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--split", choices=["train", "val", "test"], default=None)
    p.add_argument("--eval-set", action="store_true")
    p.add_argument("--min-events", type=int, default=2)
    p.add_argument("--min-duration-s", type=float, default=600.0)
    p.add_argument("--output-root", type=Path, required=True, help="Run dir; cells are written under it.")
    p.add_argument("--model-id", default=None)
    p.add_argument("--stage-a-root", type=Path, default=None,
                   help="cascade: dir of <uid>/<describe-model>.descriptions.jsonl (7-s Stage A).")
    p.add_argument("--describe-model", default="af3-hf")
    p.add_argument("--decoder", choices=["structured", "freeform"], default="freeform")
    p.add_argument("--time-unit", choices=["second", "minute"], nargs="+", default=["minute"])
    p.add_argument("--emit-description", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--chunk-clips", type=int, default=CHUNK_CLIPS,
                   help="Whole 7-s clips per model chunk (default 85 = 595 s).")
    p.add_argument("--skim-msclap", type=Path, default=None,
                   help="MSCLAP scores.jsonl (manifest grid) for --skim-thresholds.")
    p.add_argument("--skim-thresholds", type=float, nargs="+", default=None)
    p.add_argument("--skim-uniform-strides", type=int, nargs="+", default=None)
    p.add_argument("--skim-run-lengths", type=int, nargs="+", default=[1],
                   help="Clips kept per event (threshold settings); one cell per value.")
    p.add_argument("--skim-run-stride", type=int, default=1,
                   help="Clip spacing within an event's run (1 = consecutive, 4 = 28 s).")
    p.add_argument("--skim-label", default="msclap",
                   help="Name of the score source in cell names (e.g. oracle-change).")
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--force", action="store_true", help="Re-run uids that have summary.json.")
    args = p.parse_args()

    if args.skim_thresholds and args.skim_msclap is None:
        p.error("--skim-thresholds requires --skim-msclap")
    if args.arch == "cascade" and args.stage_a_root is None:
        p.error("cascade requires --stage-a-root")
    if args.arch == "e2e" and args.model not in MODELS:
        p.error(f"unknown e2e model {args.model!r}")
    settings = _settings(args)
    if not settings:
        p.error("give --skim-thresholds and/or --skim-uniform-strides")

    dcfg = _dataset_config(args.dataset)
    items = list(_load_dataset(args).iter_items())[:args.max_videos]
    scores = load_scores(args.skim_msclap) if args.skim_msclap else {}
    if args.skim_thresholds:
        missing = [it.subdir.name for it in items if it.subdir.name not in scores]
        if missing:
            raise SystemExit(f"{len(missing)} uids have no MSCLAP scores, e.g. {missing[:3]}")
    adapter = _load_model(args)
    adapter.load()

    for time_unit in args.time_unit:
        schema = make_segmentation_schema(
            labels=dcfg["labels"], time_unit=time_unit, with_description=args.emit_description,
        )
        for suffix, spec in settings:
            cdir = cell_dir(args.output_root, args.arch, args.model, time_unit, suffix,
                            args.dataset, args.describe_model)
            print(f"[run_skim] {args.arch} {time_unit} {suffix} -> {cdir} ({len(items)} videos)", flush=True)
            rows, dropped = [], []
            for i, item in enumerate(items, 1):
                uid = item.subdir.name
                out_dir = cdir / uid
                summary_path = out_dir / "summary.json"
                if summary_path.exists() and not args.force:
                    s = json.loads(summary_path.read_text())
                    rows.append({"id": item.id, "duration": s["audio_duration_s"],
                                 "skim_s": s["config"]["skim"]["skim_s"], "n_chunks": s["n_chunks"],
                                 "n_segments": s["n_segments_total"], "skipped": True})
                    continue
                print(f"  ({i}/{len(items)}) {item.id} duration={item.duration:.0f}s", flush=True)
                captions_path = (args.stage_a_root / uid / f"{args.describe_model}.descriptions.jsonl"
                                 if args.arch == "cascade" else None)
                row = _run_video_with_retry(
                    item, spec, out_dir, arch=args.arch, time_unit=time_unit, adapter=adapter,
                    args=args, dcfg=dcfg, schema=schema, scores=scores, captions_path=captions_path,
                )
                if row is None:
                    dropped.append(item.id)
                    rows.append({"id": item.id, "duration": float(item.duration), "dropped": True})
                    continue
                rows.append({"id": item.id, **row})
            live = [r for r in rows if not r.get("dropped")]
            keep_fraction = sum(r["skim_s"] for r in live) / max(1e-9, sum(r["duration"] for r in live))
            (cdir / "run_index.json").write_text(json.dumps({
                "model": f"{args.model}_skim_{suffix}", "arch": args.arch, "dataset": args.dataset,
                "time_unit": time_unit, "skim": spec, "keep_fraction": keep_fraction,
                "n_videos": len(items), "n_dropped": len(dropped), "dropped_uids": dropped,
                "videos": rows,
            }, indent=2))
            print(f"[run_skim] {time_unit} {suffix} DONE: keep_fraction={keep_fraction:.3f} "
                  f"dropped={len(dropped)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
