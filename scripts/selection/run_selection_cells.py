# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Run the Gemma cascade on selected captions and write standard cascade cells.

Selection is per 10-min window (policy picks B of its captions); two input formats:

* ``--mode fill`` (default; same as the audio-skim baselines): a recording's kept captions
  are laid back to back on one skimmed timeline and re-chunked into full inputs of
  ``--chunk-captions`` (60 = 10 min of 10-s captions). Each chunk is one Stage-B prompt;
  answers are expanded back with skim.expand_segments_by_label (each kept caption stands for the
  recording from its start to the next kept caption; first from 0, last to the end).
* ``--mode window``: each window's B captions form their own (short) prompt.

Prompts: unchanged Stage-B template, second-level output, descriptions on; one offline
vLLM Gemma4-31B engine (TP=4, temperature 0, thinking off) for all policies.
Output: <run-root>/cascB_gemma4-31b_sel{fill,}-<policy>/cascA_af3-hf/<dataset>/<uid>/
{chunk_*.json, summary.json} + run_index.json (eval_segmentation / eval_descriptions layout).

Policies: "keepall", "uniform" (B evenly spaced captions from caption 0), "random"
(seeded), "oracle" (caption 0 + caption containing each GT change of pass 1), and
"scores:<name>=<scores.jsonl>" (top-B of per-window learned scores). Recording-level policies
(no budget): "oracle-n<N>" (10-s grid: the item containing each pass-1 GT change, plus the
recording's first item, each followed by N-1 more items one every 30 s, stopping before the next
change; long_audio.inference.skim.keep_msclap on oracle scores), and
"skim7:<name>=<kept.json>" ({uid: [7-s clip indices]}, e.g. calibrated MSCLAP-cosine / probe
triggers from scripts/selection/calibrate_skim7.py): the kept 7-s clips (7-s AF3 captions from
--stage-a-7s for cascades, audio for E2E), in chunks of --chunk-clips7.

Backends: vLLM Gemma4-31B (cascade, default), sharded vLLM audio LLM (``--arch e2e``), or an
API model (``--backend api``: cascade gemini / luna via run_cascade, E2E gemini via run_e2e;
--workers threads, answers appended per job key to --answers-dir/api.jsonl, resumable).

Usage (4-GPU allocation):
    python scripts/selection/run_selection_cells.py --windows W/ego4d_test.jsonl W/egolife.jsonl \\
        --policies keepall uniform random oracle scores:rloo=R/rloo/v1/scores.jsonl \\
        --run-root runs/selection-v1/cells
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import json_repair

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.inference.prompt import ChunkContext, render_prompt_from_descriptions
from long_audio.inference.schema import parse_segments
from long_audio.boundary.oracle import gt_change_times, oracle_dist
from long_audio.inference.skim import SkimClip, expand_segments_by_label, keep_msclap, n_clips, stretches
from long_audio.selection.e2e import e2e_prompt, parse_expand, skim_plan
from long_audio.selection.scorer import build_prompt, dataset_labels, parse_and_expand
from long_audio.selection.windows import read_windows
from scripts.selection.generate_rollouts import oracle_subset, uniform_subset


def load_scores(path: str) -> dict[str, list[float]]:
    return {r["window_id"]: r["scores"] for r in map(json.loads, Path(path).read_text().splitlines()) if r}


def scaled_budget(b_full: int, n: int, n_full: int = 60) -> int:
    return min(n, max(1, round(b_full * n / n_full)))


def select(policy: str, window: dict, rng: random.Random, scores: dict, b_full: int | None = None) -> list[int]:
    n = len(window["captions"])
    b = window["budget"] if b_full is None else scaled_budget(b_full, n)
    if policy == "keepall":
        return list(range(n))
    if policy == "uniform":
        return uniform_subset(n, b)
    if policy == "random":
        return sorted(rng.sample(range(n), b))
    if policy == "oracle":
        return oracle_subset(window)
    s = scores[policy][window["window_id"]]
    return sorted(sorted(range(n), key=lambda i: -s[i])[:b])


def fill_chunks(windows: list[dict], kept: dict[int, list[int]], chunk_captions: int,
                extend: str = "forward") -> list[dict]:
    """One recording's kept captions on a skimmed timeline, cut into full chunks.

    windows: the recording's windows (sorted); kept: window_idx -> selected caption indices.
    Returns [{"clips": [SkimClip], "descs": [...], "skim_start", "skim_end"}] with clip times
    in recording seconds (src / win) and skimmed seconds (skim).
    """
    caps = []
    for w in windows:
        for i in kept[w["window_idx"]]:
            c = w["captions"][i]
            caps.append((c["start_s"] + w["start_s"], c["end_s"] + w["start_s"], c["description"]))
    return chunks_from_caps(caps, max(w["end_s"] for w in windows), chunk_captions, extend)


def chunks_from_caps(caps: list[tuple], rec_end: float, chunk_captions: int, extend: str = "forward") -> list[dict]:
    """Kept items [(start_s, end_s, description or None)] (recording time) -> fill-up chunks.

    ``extend``: which original stretch each kept item stands for (skim.stretches; the prompts do not depend on it).
    """
    caps = sorted(caps)
    wins = stretches([(s, e) for s, e, _ in caps], rec_end, extend)
    clips, descs, t = [], [], 0.0
    for k, (s, e, d) in enumerate(caps):
        win_start, win_end = wins[k]
        clips.append(SkimClip(k, s, e, win_start, win_end, t, t + (e - s)))
        descs.append({"start_s": t, "end_s": t + (e - s), "description": d})
        t += e - s
    out = []
    for a in range(0, len(clips), chunk_captions):
        cc = clips[a:a + chunk_captions]
        out.append({"clips": cc, "descs": [d for d in descs[a:a + chunk_captions] if d["description"] is not None],
                    "skim_start": cc[0].skim_start_s, "skim_end": cc[-1].skim_end_s})
    return out


def fill_prompt(dataset: str, chunk: dict, k: int, n: int) -> str:
    labels, hints = dataset_labels(dataset)
    ctx = ChunkContext(chunk_index=k, n_chunks=n, chunk_start_wallclock_s=chunk["skim_start"],
                       chunk_end_wallclock_s=chunk["skim_end"], t0_iso="1970-01-01T00:00:00Z",
                       dataset_name={"ego4d": "Ego4D", "egolife": "EgoLife"}[dataset])
    return render_prompt_from_descriptions(ctx, chunk["descs"], labels, label_hints=hints, time_unit="second",
                                           with_description=True)


def fill_expand(text: str, dataset: str, chunk: dict) -> list[dict]:
    labels, _ = dataset_labels(dataset)
    raw = json_repair.loads(text) if text else None
    segs = parse_segments(raw, chunk_start_s=0.0, labels=labels, time_unit="second") if raw else []
    segs = [{**s, "start": s["start"] + chunk["skim_start"], "end": s["end"] + chunk["skim_start"]} for s in segs]
    return expand_segments_by_label(segs, chunk["clips"])


def rec_oracle_kept(ws: list[dict], n_per: int, stride: int = 3) -> dict[int, list[int]]:
    """oracle-n<N> on a recording's 10-s grid -> window_idx -> kept caption indices."""
    grid = [(w["window_idx"], i, w["start_s"] + c["start_s"]) for w in ws for i, c in enumerate(w["captions"])]
    acts = []
    for w in ws:
        acts += [{**a, "start": a["start"] + w["start_s"], "end": a["end"] + w["start_s"]}
                 for a in w["gt"][sorted(w["gt"])[0]]]
    starts = [g[2] for g in grid]
    assert all(abs(t - 10.0 * k) < 1e-6 for k, t in enumerate(starts)), "expected a contiguous 10-s grid"
    kept_rec = keep_msclap(oracle_dist(gt_change_times(acts), len(grid), clip_s=10.0), 0.5, len(grid),
                           run_length=n_per, run_stride=stride)
    kept = {w["window_idx"]: [] for w in ws}
    for k in kept_rec:
        kept[grid[k][0]].append(grid[k][1])
    return kept


def skim7_caps(uid: str, kept: list[int], rec_end: float, captions: list | None) -> list[tuple]:
    """Kept 7-s clips -> [(start_s, end_s, description or None)] in recording time."""
    n = n_clips(rec_end)
    assert kept and kept[0] == 0 and kept[-1] < n, f"{uid}: bad 7-s kept list"
    return [(7.0 * k, min(7.0 * (k + 1), rec_end),
             (captions[k] or {}).get("description") if captions is not None else None) for k in kept]


def load_captions7(root: Path, uid: str, rec_end: float) -> list:
    from scripts.run_skim import clip_captions
    return clip_captions(root / uid / "af3-hf.descriptions.jsonl", n_clips(rec_end), rec_end)


def build_jobs(policies, windows, scores, seed, mode, chunk_captions, budgets=None, arch="cascade",
               skim7=None, stage_a_7s=None, chunk_clips7=85, extend="forward"):
    """[(policy, dataset, uid, chunk_index, n_chunks, prompt, meta)] + per-job expansion info.

    ``budgets``: full-window caption counts; each per-window policy (except keepall) is run once per
    budget under the name "<policy>-b<B>". None keeps each window's own budget. Recording-level
    policies (oracle-n<N>, skim7 names) ignore budgets. ``extend``: skim.stretches rule for fill mode
    (the stretch each kept item stands for; prompts are unchanged).
    """
    skim7 = skim7 or {}
    by_rec = defaultdict(list)
    for w in windows:
        by_rec[(w["dataset"], w["uid"])].append(w)
    runs = []
    for pol in policies:
        if budgets and pol != "keepall" and not pol.startswith("oracle-n") and pol not in skim7:
            runs += [(f"{pol}-b{b}", pol, b) for b in budgets]
        else:
            runs.append((pol, pol, None))
    jobs = []
    for name, pol, b_full in runs:
        rng = random.Random(seed)
        for (ds, uid), ws in by_rec.items():
            ws = sorted(ws, key=lambda w: w["window_idx"])
            rec_end = max(w["end_s"] for w in ws)
            grid = "10s"
            if pol in skim7:
                if uid not in skim7[pol]:
                    raise SystemExit(f"{pol}: no kept clips for {ds}/{uid}")
                caps7 = load_captions7(stage_a_7s[ds], uid, rec_end) if arch == "cascade" else None
                chunks = chunks_from_caps(skim7_caps(uid, skim7[pol][uid], rec_end, caps7), rec_end, chunk_clips7,
                                          extend)
                kept, grid = None, "7s"
            elif pol.startswith("oracle-n"):
                kept = rec_oracle_kept(ws, int(pol[len("oracle-n"):]))
            else:
                kept = {w["window_idx"]: select(pol, w, rng, scores, b_full) for w in ws}
            if mode == "window":
                for k, w in enumerate(ws):
                    prompt, clips = build_prompt(w, kept[w["window_idx"]], time_unit="second", with_description=True)
                    jobs.append({"policy": name, "dataset": ds, "uid": uid, "k": k, "n": len(ws), "prompt": prompt,
                                 "window": w, "clips": clips, "subset": kept[w["window_idx"]],
                                 "span": (w["start_s"], w["end_s"]), "grid": grid})
                continue
            if kept is not None:
                if not any(kept.values()):
                    raise SystemExit(f"{name}: nothing kept for {ds}/{uid}")
                chunks = fill_chunks(ws, kept, chunk_captions, extend)
            for k, ch in enumerate(chunks):
                plan = skim_plan(ds, ch["skim_start"], ch["skim_end"], k, len(chunks)) if arch == "e2e" else None
                prompt = e2e_prompt(ds, plan) if arch == "e2e" else fill_prompt(ds, ch, k, len(chunks))
                jobs.append({"policy": name, "dataset": ds, "uid": uid, "k": k, "n": len(chunks),
                             "prompt": prompt, "plan": plan, "chunk": ch, "grid": grid,
                             "subset": None, "span": (ch["clips"][0].win_start_s, ch["clips"][-1].win_end_s),
                             "keep_s": sum(c.src_end_s - c.src_start_s for c in ch["clips"]),
                             "rec_end": rec_end})
    return jobs


def job_key(j: dict) -> str:
    return f"{j['policy']}|{j['dataset']}|{j['uid']}|{j['k']}"


def write_cells(jobs, answers, run_root: Path, mode: str, arch: str = "cascade", model: str = "gemma4-31b") -> None:
    """answers: [(text, finish_reason)] aligned with jobs."""
    tag = "selfill" if mode == "fill" else "sel"
    grid_of = {(j["policy"], j["dataset"]): j.get("grid", "10s") for j in jobs}

    def cell_of(pol, ds):
        if arch == "e2e":
            return run_root / f"e2e_{model}_{tag}-{pol}" / ds
        stage_a = "cascA_af3-hf-7s" if grid_of[(pol, ds)] == "7s" else "cascA_af3-hf"
        return run_root / f"cascB_{model}_{tag}-{pol}" / stage_a / ds
    per_rec = defaultdict(list)
    for j, (text, finish) in zip(jobs, answers):
        if mode == "window":
            w = j["window"]
            segs = parse_and_expand(text, w, j["clips"], time_unit="second")
            segs = [{**s, "start": s["start"] + w["start_s"], "end": s["end"] + w["start_s"]} for s in segs]
        elif arch == "e2e":
            segs = parse_expand(text, j["dataset"], j["plan"], j["chunk"]["clips"], prompt=j["prompt"])
        else:
            segs = fill_expand(text, j["dataset"], j["chunk"])
        per_rec[(j["policy"], j["dataset"], j["uid"])].append((j, {
            "chunk_id": f"chunk_{j['k']:05d}", "chunk_index": j["k"], "n_chunks": j["n"],
            "chunk_start_s": j["span"][0], "chunk_end_s": j["span"][1], "decoder": "freeform",
            "n_segments": len(segs), "segments_abs": segs, "raw_text": text, "raw_json": None,
            "prompt": j["prompt"], "latency_s": None, "thinking_trace": None,
            "metadata": {"selection": {"policy": j["policy"], "mode": mode, "subset": j["subset"]},
                         "finish_reason": finish},
        }))
    index = defaultdict(list)
    for (pol, ds, uid), items in per_rec.items():
        cell = cell_of(pol, ds)
        out = cell / uid
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for j, rec in sorted(items, key=lambda x: x[0]["k"]):
            path = out / f"{rec['chunk_id']}.json"
            path.write_text(json.dumps(rec, indent=2))
            files.append(str(path))
        duration = max(j["span"][1] for j, _ in items)
        keep = sum(j.get("keep_s", 0.0) for j, _ in items) / duration if mode == "fill" else None
        (out / "summary.json").write_text(json.dumps({
            "audio_path": "", "output_dir": str(out), "model_name": model, "decoder": "freeform",
            "chunk_minutes": 10.0, "n_chunks": len(items), "n_chunks_completed": len(items),
            "n_segments_total": sum(r["n_segments"] for _, r in items), "audio_duration_s": duration,
            "config": {"selection_policy": pol, "mode": mode, "time_unit": "second", "keep_fraction": keep,
                       "grid": items[0][0].get("grid", "10s")},
            "chunk_files": files}, indent=2))
        index[(pol, ds)].append({"uid": uid, "id": f"{ds}_{uid}", "duration": duration, "keep_fraction": keep})
    for (pol, ds), vids in index.items():
        cell = cell_of(pol, ds)
        tot = sum(v["duration"] for v in vids)
        kf = sum((v["keep_fraction"] or 0) * v["duration"] for v in vids) / tot if mode == "fill" else None
        (cell / "run_index.json").write_text(json.dumps({"model": f"{model}_{tag}-{pol}", "dataset": ds,
                                                         "mode": mode, "keep_fraction": kf,
                                                         "n_videos": len(vids), "n_dropped": 0, "videos": vids},
                                                        indent=2))
        print(f"wrote {cell} ({len(vids)} videos, keep_fraction={kf})", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--windows", type=Path, nargs="+", required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--mode", choices=["fill", "window"], default="fill")
    p.add_argument("--chunk-captions", type=int, default=60)
    p.add_argument("--budgets", type=int, nargs="*", default=None,
                   help="Full-window caption budgets; cells named <policy>-b<B>.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--arch", choices=["cascade", "e2e"], default="cascade")
    p.add_argument("--model", default=None,
                   help="E2E: scripts/run_e2e.py MODELS key (default qwen3-omni); cascade: gemma4-31b (vLLM) "
                        "or, with --backend api, a run_cascade TEXT_MODELS key (gemini / luna).")
    p.add_argument("--model-id", default=None, help="API model id (e.g. gemini-3.5-flash).")
    p.add_argument("--backend", choices=["vllm", "api"], default="vllm")
    p.add_argument("--workers", type=int, default=8, help="API: concurrent requests.")
    p.add_argument("--stage-a-7s", nargs="*", default=[], help="dataset=dir with <uid>/af3-hf.descriptions.jsonl "
                                                                  "(7-s captions; cascade skim7 policies).")
    p.add_argument("--chunk-clips7", type=int, default=85, help="7-s clips per fill-up prompt (skim7 policies).")
    p.add_argument("--shard", type=int, default=0, help="E2E: run every n-th prompt (one process per GPU).")
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--answers-dir", type=Path, default=None, help="E2E: per-shard answers; --collect writes cells.")
    p.add_argument("--collect", action="store_true", help="E2E: write cells from all shards' answers.")
    p.add_argument("--tp", type=int, default=1, help="E2E vLLM tensor parallel size per process.")
    p.add_argument("--gpu-mem", type=float, default=0.80,
                   help="E2E vLLM gpu_memory_utilization (headroom for the audio encoder's activations).")
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=500)
    args = p.parse_args()

    if args.model is None:
        args.model = "qwen3-omni" if args.arch == "e2e" else "gemma4-31b"
    scores, skim7, policies = {}, {}, []
    for spec in args.policies:
        if spec.startswith("scores:"):
            name, path = spec[len("scores:"):].split("=", 1)
            scores[name] = load_scores(path)
            policies.append(name)
        elif spec.startswith("skim7:"):
            name, path = spec[len("skim7:"):].split("=", 1)
            skim7[name] = json.loads(Path(path).read_text())
            policies.append(name)
        else:
            policies.append(spec)
    if skim7 and args.mode != "fill":
        p.error("skim7 policies need --mode fill")
    stage_a_7s = {k: Path(v) for k, v in (x.split("=", 1) for x in args.stage_a_7s)}
    windows = [w for path in args.windows for w in read_windows(path)]
    jobs = build_jobs(policies, windows, scores, args.seed, args.mode, args.chunk_captions, args.budgets, args.arch,
                      skim7=skim7, stage_a_7s=stage_a_7s, chunk_clips7=args.chunk_clips7)
    print(f"{len(policies)} policies, {len(windows)} windows, mode={args.mode} -> {len(jobs)} prompts", flush=True)
    if args.dry_run:
        print(jobs[0]["prompt"][:1500])
        return 0
    if args.backend == "api":
        return run_api(args, jobs)
    if args.arch == "e2e":
        return run_e2e(args, jobs)

    from vllm import SamplingParams

    from long_audio.inference.models.vllm_text import Gemma4_31BTextAdapter
    adapter = Gemma4_31BTextAdapter(max_model_len=args.max_model_len)
    adapter.load()
    t0 = time.time()
    outs = adapter._llm.chat([[{"role": "user", "content": j["prompt"]}] for j in jobs],
                             sampling_params=SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens),
                             chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    print(f"generated {len(outs)} in {time.time() - t0:.0f}s", flush=True)
    write_cells(jobs, [(o.outputs[0].text, o.outputs[0].finish_reason) if o.outputs else ("", None) for o in outs],
                args.run_root, args.mode)
    return 0


def run_e2e(args, jobs) -> int:
    """Fill-up cells with an audio LLM: concatenated kept audio per 60-caption chunk."""
    if args.mode != "fill":
        raise SystemExit("--arch e2e supports --mode fill only")
    args.answers_dir.mkdir(parents=True, exist_ok=True)
    if args.collect:
        ans = {}
        for f in sorted(args.answers_dir.glob("shard*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    ans[r["idx"]] = (r["text"], r["finish"])
        missing = [i for i in range(len(jobs)) if i not in ans]
        if missing:
            raise SystemExit(f"{len(missing)} prompts have no answer yet, e.g. {missing[:5]}")
        write_cells(jobs, [ans[i] for i in range(len(jobs))], args.run_root, "fill", "e2e", args.model)
        return 0

    from concurrent.futures import ThreadPoolExecutor

    from long_audio.inference.skim import read_skim_audio
    from long_audio.selection.audio_scorer import manifest_audio
    from long_audio.selection.e2e import SR
    from scripts.run_e2e import load_adapter

    out = args.answers_dir / f"shard{args.shard}.jsonl"
    done = {json.loads(l)["idx"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    mine = [i for i in range(args.shard, len(jobs), args.n_shards) if i not in done]
    print(f"shard {args.shard}/{args.n_shards}: {len(mine)} prompts to go ({len(done)} done)", flush=True)

    def audio(i):
        j = jobs[i]
        path, offset = manifest_audio(j["dataset"])[j["uid"]]
        return read_skim_audio(path, j["chunk"]["clips"], sr=SR, audio_offset_s=offset)

    adapter = load_adapter(args.model, max_num_seqs=args.max_num_seqs)
    adapter.gpu_memory_utilization = args.gpu_mem
    adapter.tensor_parallel_size = args.tp
    adapter.load()
    pool = ThreadPoolExecutor(8)
    for c0 in range(0, len(mine), args.chunk_size):
        idx = mine[c0:c0 + args.chunk_size]
        t0 = time.time()
        outs = adapter.generate_batch(list(pool.map(audio, idx)), SR, [jobs[i]["prompt"] for i in idx],
                                      decoder="freeform", max_new_tokens=args.max_new_tokens, temperature=0.0)
        with out.open("a") as f:
            for i, o in zip(idx, outs):
                f.write(json.dumps({"idx": i, "text": o.raw_text, "finish": (o.metadata or {}).get("finish_reason")}) + "\n")
        print(f"shard {args.shard}: {c0 + len(idx)}/{len(mine)} ({time.time() - t0:.0f}s)", flush=True)
    return 0


def run_api(args, jobs) -> int:
    """API backend: threaded requests, answers appended per job key (resumable), then cells."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if args.answers_dir is None:
        raise SystemExit("--backend api needs --answers-dir")
    args.answers_dir.mkdir(parents=True, exist_ok=True)
    out = args.answers_dir / "api.jsonl"
    ans = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("text") is not None:
                    ans[r["key"]] = (r["text"], r["finish"])
    todo = [j for j in jobs if job_key(j) not in ans]
    print(f"api {args.arch}/{args.model}: {len(todo)} prompts to go ({len(jobs) - len(todo)} done)", flush=True)
    if todo and not args.collect:
        if args.arch == "e2e":
            from long_audio.inference.skim import read_skim_audio
            from long_audio.selection.audio_scorer import manifest_audio
            from long_audio.selection.e2e import SR
            from scripts.run_e2e import load_adapter
            adapter = load_adapter(args.model, model_id=args.model_id)
        else:
            from scripts.run_cascade import TEXT_MODELS, _load
            adapter = _load(TEXT_MODELS, args.model, args.model_id)
        adapter.load()
        lock = threading.Lock()

        def one(j):
            for attempt in range(4):
                try:
                    if args.arch == "e2e":
                        path, offset = manifest_audio(j["dataset"])[j["uid"]]
                        audio = read_skim_audio(path, j["chunk"]["clips"], sr=SR, audio_offset_s=offset)
                        o = adapter.generate(audio, SR, j["prompt"], schema=None, decoder="freeform",
                                             max_new_tokens=args.max_new_tokens, temperature=0.0)
                    else:
                        o = adapter.generate(j["prompt"], schema=None, decoder="freeform",
                                             max_new_tokens=args.max_new_tokens, temperature=0.0)
                    return j, o.raw_text, (o.metadata or {}).get("finish_reason")
                except Exception as e:  # noqa: BLE001 transient API / network errors
                    print(f"  WARN {job_key(j)} attempt {attempt + 1}: {type(e).__name__}: {e}", flush=True)
                    time.sleep(min(30 * 2 ** attempt, 300))
            return j, None, "error"

        t0, n_done = time.time(), 0
        with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
            for fut in as_completed([pool.submit(one, j) for j in todo]):
                j, text, finish = fut.result()
                with lock:
                    f.write(json.dumps({"key": job_key(j), "text": text, "finish": finish}) + "\n")
                    f.flush()
                if text is not None:
                    ans[job_key(j)] = (text, finish)
                n_done += 1
                if n_done % 100 == 0 or n_done == len(todo):
                    print(f"  {n_done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    missing = [job_key(j) for j in jobs if job_key(j) not in ans]
    if missing:
        print(f"{len(missing)} prompts still unanswered, e.g. {missing[:3]}; rerun to retry", flush=True)
        return 1
    write_cells(jobs, [ans[job_key(j)] for j in jobs], args.run_root, args.mode, args.arch, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
