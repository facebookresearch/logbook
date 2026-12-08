# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Headroom block of the main table: val top-B reward of the selectors next to random / uniform / best-of-12.

All numbers are on the fixed set of full Ego4D val windows the RL runs checkpoint on (val_check_windows.json,
written by train_rl.py), per-window prompts, reward = fAcc + lambda * description F1:
  random      mean over the 12 random subsets of the v2 val rollouts, per (window, B);
  uniform     the rollouts' evenly spaced subset;
  best-of-12  the best of those 12 random subsets (picked with GT: an oracle reference, not a method);
  regression  the regressor's own top-B (train_rl.py step-0 check);
  RL          the RL policy's top-B at its best checkpoint (train_rl.py check at best_step).

Usage:
    python scripts/selection/headroom.py --rollouts R/selection-v2/rollouts/ego4d_val.jsonl \\
        --windows W/ego4d_val.jsonl --rl R/paper-v1/rl/gemma/text_mix R/paper-v1/rl/gemma/audio-bi_mix ... \\
        --out R/paper-v1/headroom_gemma.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.windows import read_windows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rollouts", type=Path, required=True, help="v2 val rollouts (with .desc.jsonl next to it).")
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--rl", type=Path, nargs="+", required=True, help="train_rl.py output dirs (<selector>_mix).")
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    check = set(json.loads((args.rl[0] / "val_check_windows.json").read_text()))
    lam = json.loads((args.rl[0] / "metrics.json").read_text())["lam"]
    windows = {w["window_id"]: w for w in read_windows(args.windows)}
    rows = [json.loads(l) for l in args.rollouts.read_text().splitlines() if l.strip()]
    desc = [json.loads(l) for l in args.rollouts.with_suffix(".desc.jsonl").read_text().splitlines() if l.strip()]
    rand, unif = defaultdict(list), {}
    for r, d in zip(rows, desc):
        if r["window_id"] not in check or len(windows[r["window_id"]]["captions"]) != 60 or r["budget"] not in args.budgets:
            continue
        v = r["reward"] + lam * d["desc_f1"]
        if r["kind"] == "random":
            rand[(r["window_id"], r["budget"])].append(v)
        elif r["kind"] == "uniform":
            unif[(r["window_id"], r["budget"])] = v
    out = {"lam": lam, "n_windows": len(check), "rows": {}}

    def row(name, per_b):
        out["rows"][name] = {**{str(b): float(np.mean(per_b[b])) for b in args.budgets},
                             "mean": float(np.mean([np.mean(per_b[b]) for b in args.budgets]))}

    row("random", {b: [np.mean(v) for (w, bb), v in rand.items() if bb == b] for b in args.budgets})
    row("uniform", {b: [v for (w, bb), v in unif.items() if bb == b] for b in args.budgets})
    row("best-of-12", {b: [max(v) for (w, bb), v in rand.items() if bb == b] for b in args.budgets})
    for d in args.rl:
        name = d.name.removesuffix("_mix")
        log = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if l.strip()]
        m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else None
        checks = {r["step"]: r for r in log if "check_reward" in r}
        s0 = checks.get(0)
        if s0:
            out["rows"][f"{name} regression"] = {**{str(b): s0["check_by_budget"][str(b)] for b in args.budgets},
                                                 "mean": s0["check_reward"]}
        if m:
            sb = checks[m["best_step"]]
            out["rows"][f"{name} RL"] = {**{str(b): sb["check_by_budget"][str(b)] for b in args.budgets},
                                         "mean": sb["check_reward"], "best_step": m["best_step"]}
    args.out.write_text(json.dumps(out, indent=2))
    for k, v in out["rows"].items():
        print(f"{k:24s} " + " ".join(f"B{b}={v[str(b)]:.3f}" for b in args.budgets) + f"  mean={v['mean']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
