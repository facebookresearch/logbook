# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Description-F1 reward for caption-selection rollouts (long_audio/selection/desc_reward.py).

Stages (rollouts must come from generate_rollouts.py --with-description):
  afg      OLMo-3-7B atomic facts for every distinct segment description -> <work>/facts.json
  pairs    enumerate time-overlapping NLI pairs of every rollout, de-duplicated
           -> <work>/vocab.json, <work>/pairs.npy (sorted unique int64 keys)
  nli      BART-MNLI P(entail) for shard i/N of the unique pairs -> <work>/probs_<i>.npy
  combine  fold to per-rollout P/R/F1 -> <rollouts stem>.desc.jsonl next to each rollouts
           file (one row per rollout line: {window_id, kind, budget, facc, desc_p,
           desc_r, desc_f1, n_pred_atoms})

Usage (GPU host):
    python scripts/selection/desc_reward.py afg --rollouts R/v2/ego4d_train.jsonl R/v2/ego4d_val.jsonl --work R/v2/desc
    python scripts/selection/desc_reward.py pairs --rollouts ... --windows W/ego4d_train.jsonl W/ego4d_val.jsonl --work R/v2/desc
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python scripts/selection/desc_reward.py nli --work R/v2/desc --shard $i --n-shards 4 & done; wait
    python scripts/selection/desc_reward.py combine --rollouts ... --windows ... --work R/v2/desc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.desc_reward import (
    Vocab,
    covered,
    direction_keys,
    f1_from_counts,
    pred_atoms,
    window_gt_atoms,
)
from long_audio.selection.windows import read_windows

EGO4D_MANIFEST = REPO_ROOT / "long_audio/datasets/ego4d/annotated_manifest.json"


def iter_rollouts(paths):
    for path in paths:
        with Path(path).open() as f:
            for line in f:
                if line.strip():
                    yield path, json.loads(line)


def load_context(args):
    windows = {w["window_id"]: w for p in args.windows for w in read_windows(p)}
    manifest = json.loads(EGO4D_MANIFEST.read_text())
    videos = {v["uid"]: v for v in manifest["videos"]}
    facts = json.loads((args.work / "facts.json").read_text())
    return windows, videos, facts


def rollout_structure(row, windows, videos, facts, vocab, gt_cache):
    """Per pass: (recall keys, recall hidx, n_gt, precision keys, precision hidx, n_pred)."""
    w = windows[row["window_id"]]
    if w["window_id"] not in gt_cache:
        gt_cache[w["window_id"]] = window_gt_atoms(videos[w["uid"]], w["start_s"], w["start_s"] + w["duration_s"])
    pa = pred_atoms(row.get("segments", []), facts)
    out = []
    for gt in gt_cache[w["window_id"]].values():
        rk, rh = direction_keys(gt, pa, vocab)   # recall: hypotheses = GT, premises = pred
        pk, ph = direction_keys(pa, gt, vocab)   # precision: hypotheses = pred, premises = GT
        out.append((rk, rh, len(gt), pk, ph, len(pa)))
    return out, len(pa)


def cmd_afg(args):
    from long_audio.eval.description.pipeline import AFGConfig, run_afg
    descs = sorted({s["description"] for _, r in iter_rollouts(args.rollouts)
                    for s in r.get("segments", []) if s.get("description")})
    print(f"{len(descs)} distinct descriptions", flush=True)
    t0 = time.time()
    facts = run_afg([(d, d) for d in descs], AFGConfig(tensor_parallel_size=args.tp))
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "facts.json").write_text(json.dumps({d: facts.get(d, []) for d in descs}))
    print(f"afg done in {time.time() - t0:.0f}s -> {args.work / 'facts.json'}", flush=True)


def cmd_pairs(args):
    windows, videos, facts = load_context(args)
    vocab, gt_cache, keys, n = Vocab(), {}, [], 0
    for _, row in iter_rollouts(args.rollouts):
        st, _ = rollout_structure(row, windows, videos, facts, vocab, gt_cache)
        for rk, _, _, pk, _, _ in st:
            keys += [rk, pk]
        n += 1
    allk = np.concatenate(keys) if keys else np.zeros(0, dtype=np.int64)
    uniq = np.unique(allk)
    np.save(args.work / "pairs.npy", uniq)
    (args.work / "vocab.json").write_text(json.dumps(vocab.texts))
    print(f"{n} rollouts, {len(allk)} pairs, {len(uniq)} unique, {len(vocab.texts)} texts", flush=True)


def cmd_nli(args):
    import torch

    from long_audio.eval.description.nli import BartMNLI
    uniq = np.load(args.work / "pairs.npy")
    texts = json.loads((args.work / "vocab.json").read_text())
    lo = len(uniq) * args.shard // args.n_shards
    hi = len(uniq) * (args.shard + 1) // args.n_shards
    nli = BartMNLI(batch_size=args.batch_size, max_length=128)
    if nli.device == "cuda":
        nli.model.half()
    sl = uniq[lo:hi]
    out = np.zeros(len(sl), dtype=np.float32)
    t0 = time.time()
    step = 200_000
    with torch.inference_mode():
        for a in range(0, len(sl), step):
            k = sl[a:a + step]
            pairs = [(texts[int(x >> 32)], texts[int(x & 0xFFFFFFFF)]) for x in k]
            out[a:a + len(k)] = nli.entail_probs(pairs)
            print(f"shard {args.shard}: {a + len(k)}/{len(sl)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(args.work / f"probs_{args.shard}.npy", out)


def cmd_combine(args):
    windows, videos, facts = load_context(args)
    texts = json.loads((args.work / "vocab.json").read_text())
    vocab = Vocab()
    for t in texts:
        vocab(t)
    uniq = np.load(args.work / "pairs.npy")
    shards = sorted(args.work.glob("probs_*.npy"), key=lambda p: int(p.stem.split("_")[1]))
    probs = np.concatenate([np.load(p) for p in shards])
    assert len(probs) == len(uniq), (len(probs), len(uniq))

    def lookup(k):
        return probs[np.searchsorted(uniq, k)] if len(k) else np.zeros(0)

    gt_cache, outs = {}, {}
    for path, row in iter_rollouts(args.rollouts):
        st, n_pred = rollout_structure(row, windows, videos, facts, vocab, gt_cache)
        rc = gn = ps = pn = 0
        for rk, rh, n_gt, pk, ph, n_pa in st:
            rc += covered(n_gt, rh, lookup(rk))
            ps += covered(n_pa, ph, lookup(pk))
            gn += n_gt
            pn += n_pa
        rec = {"window_id": row["window_id"], "kind": row["kind"], "budget": row.get("budget"),
               "facc": row["reward"], **f1_from_counts(rc, gn, ps, pn), "n_pred_atoms": n_pred}
        outs.setdefault(path, []).append(rec)
    for path, rows in outs.items():
        dst = Path(path).with_suffix(".desc.jsonl")
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
        f1 = np.array([r["desc_f1"] for r in rows])
        print(f"{dst}: {len(rows)} rows, mean desc F1 {f1.mean():.3f}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["afg", "pairs", "nli", "combine"])
    p.add_argument("--rollouts", type=Path, nargs="*", default=[])
    p.add_argument("--windows", type=Path, nargs="*", default=[])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    {"afg": cmd_afg, "pairs": cmd_pairs, "nli": cmd_nli, "combine": cmd_combine}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
