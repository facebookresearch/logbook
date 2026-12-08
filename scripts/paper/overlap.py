# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Overlap of the items different selectors keep (analysis table): mean Jaccard of per-window kept sets.

For every pair of selectors (top-B of their per-window scores, B scaled for tail windows as in the cells) and
uniform, the mean over test windows of |A & B| / |A | B|, per budget and dataset; "chance" is the expected
Jaccard of two independent random B-subsets of the same windows (Monte Carlo).
Writes runs/paper-v1/overlap.json and prints one table per (system, dataset). Keys "all/<dataset>/B<b>" hold the
pairs across both systems' selectors (names prefixed "Casc. Gemma: " / "E2E Qwen: "; the windows are shared), e.g. for
comparing the text skim model of the cascade with the audio skim models of the E2E system.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.windows import read_windows
from scripts.selection.generate_rollouts import uniform_subset
from scripts.selection.run_selection_cells import scaled_budget

R = REPO_ROOT / "runs"
SELECTORS = {
    "Casc. Gemma": {"text": R / "selection-v2/models/text_mix/scores.jsonl",
                    "audio-bi": R / "selection-v2/models/audio-bi_mix/scores.jsonl",
                    "audio-none": R / "selection-v2/models/audio-none_mix/scores.jsonl",
                    "text RL": R / "paper-v1/rl/gemma/text_mix/scores.jsonl",
                    "audio-bi RL": R / "paper-v1/rl/gemma/audio-bi_mix/scores.jsonl",
                    "audio-none RL": R / "paper-v1/rl/gemma/audio-none_mix/scores.jsonl"},
    "E2E Qwen": {"audio-bi": R / "selection-v2-e2e-qwen/models/audio-bi_mix/scores.jsonl",
                 "audio-none": R / "selection-v2-e2e-qwen/models/audio-none_mix/scores.jsonl",
                 "audio-bi RL": R / "paper-v1/rl_v2/qwen/audio-bi_mix/scores.jsonl",
                 "audio-none RL": R / "paper-v1/rl_v2/qwen/audio-none_mix/scores.jsonl"},
}


def topb(s, b):
    return set(np.argsort(-np.asarray(s), kind="stable")[:b].tolist())


def jacc(a, b):
    return len(a & b) / len(a | b)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--windows", type=Path, nargs="+",
                   default=[R / "selection-v1/windows/ego4d_test.jsonl", R / "selection-v1/windows/egolife.jsonl"])
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--out", type=Path, default=R / "paper-v1/overlap.json")
    args = p.parse_args()
    rng = random.Random(0)
    windows = [w for path in args.windows for w in read_windows(path)]
    out = {}
    systems = dict(SELECTORS)
    systems["all"] = {f"{sy}: {n}": path for sy, sels in SELECTORS.items() for n, path in sels.items()}
    for system, sels in systems.items():
        scores = {}
        for name, path in sels.items():
            if path.exists():
                scores[name] = {r["window_id"]: r["scores"] for r in map(json.loads, path.read_text().splitlines()) if r}
        names = list(scores) + ["uniform"]
        for ds in sorted({w["dataset"] for w in windows}):
            ws = [w for w in windows if w["dataset"] == ds]
            for b_full in args.budgets:
                kept = {n: [] for n in names}
                chance = []
                for w in ws:
                    n = len(w["captions"])
                    b = scaled_budget(b_full, n)
                    for name in scores:
                        kept[name].append(topb(scores[name][w["window_id"]], b))
                    kept["uniform"].append(set(uniform_subset(n, b)))
                    chance.append(np.mean([jacc(set(rng.sample(range(n), b)), set(rng.sample(range(n), b)))
                                           for _ in range(20)]))
                tab = {f"{a} | {c}": float(np.mean([jacc(x, y) for x, y in zip(kept[a], kept[c])]))
                       for a, c in itertools.combinations(names, 2)}
                tab["chance"] = float(np.mean(chance))
                out[f"{system}/{ds}/B{b_full}"] = tab
                print(f"{system} {ds} B={b_full}: chance {tab['chance']:.3f}; "
                      + "; ".join(f"{k} {v:.3f}" for k, v in tab.items() if k != "chance"), flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
