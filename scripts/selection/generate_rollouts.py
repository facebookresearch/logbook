# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Score caption subsets of 10-min windows with the frozen Gemma cascade (Stage B).

For each window: M random size-B subsets (kind "random", the additive model's
training data) plus diagnostic subsets -- "uniform" (B evenly spaced captions,
starting at caption 0), "keepall" (every caption) and "oracle" (caption 0 plus the
caption containing each GT label change of pass 1). Each subset becomes a
skim-format prompt (long_audio.selection.scorer); all prompts go through one
offline vLLM engine with the cascade's Gemma4-31B settings (TP=4, temperature 0,
thinking off), and are scored by window frame accuracy.

``--budgets`` (v2): instead of the window's single budget, draw ``--m`` random subsets
for each listed budget (caption counts for a full 60-caption window, scaled by n/60
for shorter tail windows), plus a uniform subset per budget and one keep-all; no
oracle. ``--with-description`` asks Gemma for segment descriptions (the eval prompt)
and stores the expanded window-relative segments, for the description reward
(scripts/selection/desc_reward.py). Prompts are generated in chunks of
``--chunk-size`` and appended, so an interrupted run resumes where it stopped.

``--arch e2e --model qwen3-omni``: the subset's 10-s caption spans' AUDIO is concatenated
(long_audio.selection.e2e) and sent with the unchanged E2E prompt to the audio LLM (the
run_e2e adapter, thinking off, temperature 0, freeform); ``--shard i --n-shards N`` runs
every N-th prompt (one data-parallel process per GPU), each shard writing its own --out.

Writes <out> (jsonl): {job, window_id, kind, budget, subset, reward, n_segments,
finish_reason, raw_text[, segments]}.

Usage (GPU host, inside the held allocation):
    python scripts/selection/generate_rollouts.py --windows W/ego4d_train.jsonl \\
        --n-windows 100 --m 32 --out R/pilot_ego4d_train.rollouts.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.boundary.oracle import gt_change_times
from long_audio.selection.scorer import build_prompt, score_selection
from long_audio.selection.windows import read_windows


def uniform_subset(n: int, b: int) -> list[int]:
    return sorted({min(n - 1, round(k * n / b)) for k in range(b)})


def oracle_subset(window: dict) -> list[int]:
    acts = window["gt"][sorted(window["gt"])[0]]
    caps = window["captions"]
    idx = {0}
    for c in gt_change_times(acts):
        idx.add(next((i for i, cap in enumerate(caps) if cap["start_s"] <= c < cap["end_s"]),
                     min(range(len(caps)), key=lambda i: abs(caps[i]["start_s"] - c))))
    return sorted(idx)


def subsets_for(window: dict, m: int, rng: random.Random) -> list[tuple[str, list[int]]]:
    n, b = len(window["captions"]), window["budget"]
    out = [("random", sorted(rng.sample(range(n), b))) for _ in range(m)]
    out += [("uniform", uniform_subset(n, b)), ("keepall", list(range(n))), ("oracle", oracle_subset(window))]
    return out


def scaled_budget(b_full: int, n: int, n_full: int = 60) -> int:
    """Budget for an n-caption window given the full-window budget (at least 1, at most n)."""
    return min(n, max(1, round(b_full * n / n_full)))


def subsets_multi_budget(window: dict, budgets: list[int], m: int,
                         rng: random.Random) -> list[tuple[str, int, list[int]]]:
    """(kind, budget, subset): m random + 1 uniform per distinct scaled budget, plus one keep-all."""
    n = len(window["captions"])
    out = []
    for b in sorted({scaled_budget(b, n) for b in budgets}):
        out += [("random", b, sorted(rng.sample(range(n), b))) for _ in range(m)]
        out.append(("uniform", b, uniform_subset(n, b)))
    out.append(("keepall", n, list(range(n))))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-windows", type=int, default=None, help="Random sample of windows (default: all).")
    p.add_argument("--full-only", action="store_true", help="Only windows with 60 captions.")
    p.add_argument("--m", type=int, default=32, help="Random subsets per window (per budget with --budgets).")
    p.add_argument("--budgets", type=int, nargs="*", default=None,
                   help="Full-window caption budgets to sample (v2), e.g. 1 2 4 8 16.")
    p.add_argument("--with-description", action="store_true", help="Ask for segment descriptions.")
    p.add_argument("--chunk-size", type=int, default=5000)
    p.add_argument("--arch", choices=["cascade", "e2e", "snapshot"], default="cascade")
    p.add_argument("--florence-path", type=Path, default=None,
                   help="snapshot: Florence-2 captions.jsonl (frame captions) for the windows' videos.")
    p.add_argument("--model", default="qwen3-omni", help="E2E: scripts/run_e2e.py MODELS key.")
    p.add_argument("--keep-budgets", type=int, nargs="*", default=None,
                   help="E2E: only run subsets whose (scaled) budget comes from these full-window budgets; "
                        "job ids still follow --budgets so earlier rows stay aligned.")
    p.add_argument("--no-keepall", action="store_true", help="E2E: skip the keep-all subset.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--tp", type=int, default=1, help="E2E vLLM tensor parallel size per process.")
    p.add_argument("--gpu-mem", type=float, default=0.80,
                   help="E2E vLLM gpu_memory_utilization (headroom for the audio encoder's activations).")
    p.add_argument("--max-num-seqs", type=int, default=64, help="E2E vLLM concurrency.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--dry-run", action="store_true", help="Build prompts only (no GPU).")
    args = p.parse_args()

    rng = random.Random(args.seed)
    windows = read_windows(args.windows)
    if args.full_only:
        windows = [w for w in windows if len(w["captions"]) == 60]
    if args.n_windows is not None and args.n_windows < len(windows):
        windows = rng.sample(windows, args.n_windows)
    if args.arch == "snapshot":
        return run_snapshot(args, windows, rng)
    jobs = []  # (window, kind, budget, subset, prompt, clips)
    for w in windows:
        subs = (subsets_multi_budget(w, args.budgets, args.m, rng) if args.budgets
                else [(k, w["budget"], s) for k, s in subsets_for(w, args.m, rng)])
        for kind, b, sub in subs:
            if args.arch == "e2e":
                jobs.append((w, kind, b, sub, None, None))
                continue
            prompt, clips = build_prompt(w, sub, time_unit="second", with_description=args.with_description)
            jobs.append((w, kind, b, sub, prompt, clips))
    print(f"{len(windows)} windows -> {len(jobs)} prompts", flush=True)
    if args.arch == "e2e":
        return run_e2e(args, jobs)
    if args.dry_run:
        print(jobs[0][4][:3000])
        return 0
    done = 0
    if args.out.exists():
        done = sum(1 for line in args.out.open() if line.strip())
        print(f"resuming after {done} rows", flush=True)

    from vllm import SamplingParams

    from long_audio.inference.models.vllm_text import Gemma4_31BTextAdapter

    adapter = Gemma4_31BTextAdapter(max_model_len=args.max_model_len)
    adapter.load()
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for c0 in range(done, len(jobs), args.chunk_size):
        chunk = jobs[c0:c0 + args.chunk_size]
        t0 = time.time()
        outs = adapter._llm.chat([[{"role": "user", "content": j[4]}] for j in chunk], sampling_params=sampling,
                                 chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with args.out.open("a") as f:
            for (w, kind, b, sub, _, clips), o in zip(chunk, outs):
                text = o.outputs[0].text if o.outputs else ""
                sc = score_selection(text, w, clips, time_unit="second")
                row = {"window_id": w["window_id"], "kind": kind, "budget": b, "subset": sub,
                       "reward": sc["reward"], "n_segments": len(sc["segments"]),
                       "finish_reason": o.outputs[0].finish_reason if o.outputs else None, "raw_text": text}
                if args.with_description:
                    row["segments"] = sc["segments"]
                f.write(json.dumps(row) + "\n")
        print(f"{c0 + len(chunk)}/{len(jobs)} prompts ({time.time() - t0:.0f}s for this chunk)", flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


def frame_accuracy_raster(segments: list[dict], window: dict) -> float:
    """Per-second frame accuracy vs each GT pass (mean over passes); uncovered seconds count as wrong.
    Fallback for predictions the eval metric's contiguity contract rejects."""
    import math
    accs = []
    for acts in window["gt"].values():
        dur = int(math.ceil(max(a["end"] for a in acts)))
        gt = [None] * dur
        for a in acts:
            for t in range(int(a["start"]), min(dur, int(math.ceil(a["end"])))):
                gt[t] = a["event"]
        pred = [None] * dur
        for sgm in sorted(segments, key=lambda x: x["start"]):
            for t in range(max(0, int(sgm["start"])), min(dur, int(math.ceil(sgm["end"])))):
                pred[t] = sgm["label"]
        accs.append(sum(p is not None and p == g for p, g in zip(pred, gt)) / max(1, dur))
    return sum(accs) / len(accs)


def run_snapshot(args, windows, rng) -> int:
    """Snapshot rollouts: per window and K, m random trigger sets (+ the evenly spaced one); each becomes
    the full-window cascade prompt with Florence captions at the frames right after the triggered chunks
    (long_audio.selection.snapshot), answered by Gemma4-31B at minute level and scored by frame accuracy."""
    from long_audio.selection.scorer import frame_accuracy_reward
    from long_audio.selection.snapshot import FrameCaptions, parse_window, scaled_k, snapshot_prompt, uniform_triggers

    frames = FrameCaptions(args.florence_path)
    n_win = {}
    for w in windows:
        n_win[w["uid"]] = n_win.get(w["uid"], 0) + 1
    jobs = []
    for w in windows:
        n = len(w["captions"])
        if n < 2 or w["uid"] not in frames.by_uid:
            continue
        w["n_windows"] = n_win[w["uid"]]
        for k in sorted({scaled_k(b, n) for b in args.budgets}):
            subs = [("random", sorted(rng.sample(range(n - 1), k))) for _ in range(args.m)]
            subs.append(("uniform", uniform_triggers(n, k)))
            jobs += [(w, kind, k, sub) for kind, sub in subs]
    print(f"{len(windows)} windows -> {len(jobs)} snapshot prompts", flush=True)
    if args.dry_run:
        print(snapshot_prompt(jobs[0][0], jobs[0][3], frames)[-2500:])
        return 0
    done = sum(1 for line in args.out.open() if line.strip()) if args.out.exists() else 0
    from vllm import SamplingParams

    from long_audio.inference.models.vllm_text import Gemma4_31BTextAdapter
    adapter = Gemma4_31BTextAdapter(max_model_len=args.max_model_len)
    adapter.load()
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for c0 in range(done, len(jobs), args.chunk_size):
        chunk = jobs[c0:c0 + args.chunk_size]
        t0 = time.time()
        prompts = [snapshot_prompt(w, sub, frames) for w, _, _, sub in chunk]
        outs = adapter._llm.chat([[{"role": "user", "content": pr}] for pr in prompts], sampling_params=sampling,
                                 chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with args.out.open("a") as f:
            for (w, kind, k, sub), o in zip(chunk, outs):
                text = o.outputs[0].text if o.outputs else ""
                segs = parse_window(text, w)
                try:
                    reward, fallback = frame_accuracy_reward(segs, w), False
                except Exception:  # metric contract rejected the prediction: per-second comparison instead
                    reward, fallback = frame_accuracy_raster(segs, w), True
                f.write(json.dumps({
                                    "window_id": w["window_id"], "kind": kind, "budget": k, "subset": sub,
                                    "reward": reward, "reward_fallback": fallback, "n_segments": len(segs),
                                    "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
                                    "raw_text": text, "segments": segs}) + "\n")
        print(f"{c0 + len(chunk)}/{len(jobs)} prompts ({time.time() - t0:.0f}s for this chunk)", flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


def run_e2e(args, jobs) -> int:
    """E2E rollouts: skimmed audio of each subset -> audio LLM -> expanded segments -> reward."""
    from concurrent.futures import ThreadPoolExecutor

    from long_audio.inference.skim import read_skim_audio
    from long_audio.selection.audio_scorer import manifest_audio
    from long_audio.selection.e2e import SR, e2e_prompt, parse_expand, skim_plan, window_subset_clips
    from long_audio.selection.scorer import frame_accuracy_reward

    def wanted(i):
        w, kind, b, *_ = jobs[i]
        if kind == "keepall":
            return not args.no_keepall
        return args.keep_budgets is None or b in {scaled_budget(k, len(w["captions"])) for k in args.keep_budgets}

    done_ids = ({json.loads(l)["job"] for l in args.out.open() if l.strip()} if args.out.exists() else set())
    mine = [i for i in range(args.shard, len(jobs), args.n_shards) if wanted(i) and i not in done_ids]
    done = 0
    print(f"shard {args.shard}/{args.n_shards}: {len(mine)} prompts to go ({len(done_ids)} rows already written)",
          flush=True)

    def prep(i):
        w, kind, b, sub, _, _ = jobs[i]
        rel, src = window_subset_clips(w, sub)
        plan = skim_plan(w["dataset"], 0.0, rel[-1].skim_end_s)
        path, offset = manifest_audio(w["dataset"])[w["uid"]]
        audio = read_skim_audio(path, src, sr=SR, audio_offset_s=offset)
        return i, rel, plan, e2e_prompt(w["dataset"], plan), audio

    if args.dry_run:
        i, rel, plan, prompt, audio = prep(mine[0])
        print(f"audio {len(audio) / SR:.1f}s for {len(rel)} clips\n{prompt[-1500:]}")
        return 0
    from scripts.run_e2e import load_adapter
    adapter = load_adapter(args.model, max_num_seqs=args.max_num_seqs)
    adapter.gpu_memory_utilization = args.gpu_mem
    adapter.tensor_parallel_size = args.tp
    adapter.load()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(16)
    for c0 in range(done, len(mine), args.chunk_size):
        t0 = time.time()
        batch = list(pool.map(prep, mine[c0:c0 + args.chunk_size]))
        outs = adapter.generate_batch([a for *_, a in batch], SR, [p for _, _, _, p, _ in batch],
                                      decoder="freeform", max_new_tokens=args.max_new_tokens, temperature=0.0)
        with args.out.open("a") as f:
            for (i, rel, plan, prompt, _), o in zip(batch, outs):
                w, kind, b, sub, _, _ = jobs[i]
                segs = parse_expand(o.raw_text, w["dataset"], plan, rel, prompt=prompt)
                f.write(json.dumps({"job": i, "window_id": w["window_id"], "kind": kind, "budget": b, "subset": sub,
                                    "reward": frame_accuracy_reward(segs, w), "n_segments": len(segs),
                                    "finish_reason": (o.metadata or {}).get("finish_reason"),
                                    "raw_text": o.raw_text, "segments": segs}) + "\n")
        print(f"shard {args.shard}: {c0 + len(batch)}/{len(mine)} ({time.time() - t0:.0f}s for this chunk)", flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
