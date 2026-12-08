# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Re-extend stored uniform-skim cells with another extension rule (no new inference).

The full system only sees the skimmed timeline, so the rule that maps its predictions back to the recording
(skim.stretches: forward = the paper's default, midpoint, backward) can be changed after the fact. For each
source cell <prefix>_selfill-uniform-b<B> this rebuilds the jobs with run_selection_cells.build_jobs(extend=rule),
checks every rebuilt prompt against the stored one, and re-expands the stored raw answers into a new cell
<prefix>_selfill-uniform_<rule>-b<B> under --out-root (written by run_selection_cells.write_cells, the same writer
as the original cells). --check-forward instead re-expands with the default rule and counts chunks whose
segments differ from the stored ones (expected: 0).

    python scripts/paper/reextend_cells.py --rules midpoint backward
    python scripts/paper/reextend_cells.py --check-forward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.e2e import parse_expand
from long_audio.selection.windows import read_windows
from scripts.paper.repro import cell_dataset_dir, find_root
from scripts.selection.run_selection_cells import build_jobs, fill_expand, write_cells

RUNS = REPO_ROOT / "runs"
W = RUNS / "selection-v1/windows"
# prefix -> (arch, model, captions per fill-up chunk)
SYSTEMS = {"cascB_gemma4-31b": ("cascade", "gemma4-31b", 60), "e2e_qwen3-omni": ("e2e", "qwen3-omni", 8)}


def stored_answers(prefix: str, budget: int, jobs: list[dict]) -> list[tuple[str, str]]:
    src = f"{prefix}_selfill-uniform-b{budget}"
    root = find_root(src)
    out = []
    for j in jobs:
        f = cell_dataset_dir(root, src, prefix, "uniform", j["dataset"]) / j["uid"] / f"chunk_{j['k']:05d}.json"
        rec = json.loads(f.read_text())
        if rec["prompt"] != j["prompt"]:
            raise SystemExit(f"prompt mismatch: {f}")
        out.append((rec.get("raw_text") or "", (rec.get("metadata") or {}).get("finish_reason"), rec, f))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rules", nargs="+", default=["midpoint", "backward"], choices=["forward", "midpoint", "backward"])
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--out-root", type=Path, default=RUNS / "paper-v1/cells")
    p.add_argument("--check-forward", action="store_true")
    args = p.parse_args()
    windows = [w for f in ("ego4d_test.jsonl", "egolife.jsonl") for w in read_windows(W / f)]
    for prefix in args.systems:
        arch, model, chunk = SYSTEMS[prefix]
        for b in args.budgets:
            for rule in (["forward"] if args.check_forward else args.rules):
                jobs = build_jobs(["uniform"], windows, {}, 0, "fill", chunk, [b], arch, extend=rule)
                ans = stored_answers(prefix, b, jobs)
                if args.check_forward:
                    diff = 0
                    for j, (text, _, rec, _) in zip(jobs, ans):
                        segs = (parse_expand(text, j["dataset"], j["plan"], j["chunk"]["clips"], prompt=j["prompt"])
                                if arch == "e2e" else fill_expand(text, j["dataset"], j["chunk"]))
                        diff += json.loads(json.dumps(segs)) != rec["segments_abs"]
                    print(f"{prefix} uniform-b{b}: {len(jobs)} chunks, {diff} differ from stored", flush=True)
                    continue
                for j in jobs:
                    j["policy"] = f"uniform_{rule}-b{b}"
                write_cells(jobs, [(t, fr) for t, fr, _, _ in ans], args.out_root, "fill", arch, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
