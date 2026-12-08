# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Collect every paper-v1 skim cell into one table: listening rate, fAcc / bF1 / evER / dF1 with bootstrap CIs.

Cells are found by name under the run roots below (fill-up cells: <prefix>_selfill-<policy>[/<cascA>]/<dataset>);
segmentation from <cell>/eval_segmentation.json, descriptions from
<root>/eval_descriptions/<dataset>/<desc name>/cells/<desc name>/<uid>/summary_facts.json.
CIs: 95% percentile bootstrap over recordings (long_audio.eval.bootstrap), with the same resample indices for
every cell of a dataset. Writes runs/paper-v1/results.json (list of rows); each row carries "repro": the single
command that reproduces it (scripts/paper/repro.py) plus its generate / seg-eval steps.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.eval.bootstrap import bootstrap, counts_matrix, desc_counts, resample_indices, seg_counts
from scripts.paper.repro import commands

RUNS = REPO_ROOT / "runs"
ROOTS = [RUNS / "paper-v1/cells", RUNS / "selection-v2/cells", RUNS / "selection-v2-e2e-qwen/cells",
         RUNS / "selection-v1/cells"]
SYSTEMS = {"cascB_gemma4-31b": "Casc. Gemma", "e2e_qwen3-omni": "E2E Qwen", "cascB_gemini": "Casc. Gemini",
           "e2e_gemini": "E2E Gemini", "cascB_luna": "Casc. Luna"}
PAT = re.compile(r"^(cascB_gemma4-31b|e2e_qwen3-omni|cascB_gemini|e2e_gemini|cascB_luna)_selfill-(.+)$")


def method_of(policy: str) -> tuple[str, str | None]:
    """policy -> (method, budget/operating point label)."""
    m = re.match(r"^(.*)-b(\d+)$", policy)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"^(oracle)-n(\d+)$", policy)
    if m:
        return "oracle", m.group(2)
    m = re.match(r"^(cos|probe)-r(\d+)$", policy)
    if m:
        return m.group(1), m.group(2)
    return policy, None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=RUNS / "paper-v1/results.json")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    seen, rows, idx_cache, uid_cache = set(), [], {}, {}
    for root in ROOTS:
        if not root.is_dir():
            continue
        for c in sorted(root.iterdir()):
            m = PAT.match(c.name)
            if not m or c.name in seen:
                continue  # first root wins (paper-v1 over older runs)
            seen.add(c.name)
            for seg_json in sorted(c.glob("**/eval_segmentation.json")):
                ds_dir = seg_json.parent
                ds = ds_dir.name
                rel = ds_dir.relative_to(root)
                desc_name = "__".join(rel.parts[:-1])
                desc_dir = root / "eval_descriptions" / ds / desc_name / "cells" / desc_name
                seg = seg_counts(seg_json)
                desc = desc_counts(desc_dir) if desc_dir.is_dir() else None
                if ds not in uid_cache:
                    uid_cache[ds] = sorted(seg)
                    idx_cache[ds] = resample_indices(len(uid_cache[ds]), args.n_boot)
                uids = uid_cache[ds]
                if set(seg) != set(uids):
                    print(f"WARN {c.name}/{ds}: {len(set(uids) - set(seg))} recordings missing", flush=True)
                mat = counts_matrix(uids, seg, desc if desc and len(desc) == len(uids) else None)
                ci = bootstrap(mat, idx_cache[ds])
                s = json.loads(seg_json.read_text())
                ri = json.loads((ds_dir / "run_index.json").read_text()) if (ds_dir / "run_index.json").exists() else {}
                kf = ri.get("keep_fraction")
                method, op = method_of(m.group(2))
                row = {"system": SYSTEMS[m.group(1)], "cell": c.name, "dataset": ds, "method": method, "op": op,
                       "listened_s": 600.0 * kf if kf is not None else None,
                       "fAcc": ci["fAcc"], "bF1": s["macro"]["boundary_f1"],
                       "evER": s["macro"]["event_error_rate"], "n": len(seg)}
                if desc and len(desc) == len(uids):
                    row.update({k: ci[k] for k in ("dF1", "dR", "dP")})
                rc = commands(c.name, ds)
                row["repro"] = {"cmd": f"python scripts/paper/repro.py {c.name} {ds}",
                                "generate": rc["generate"], "seg": rc["seg"]}
                rows.append(row)
    args.out.write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
