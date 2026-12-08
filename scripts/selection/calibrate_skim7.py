# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Threshold-triggered 7-s skims at target listening rates, calibrated on Ego4D val.

For a per-edge score (MSCLAP neighbour cosine distance ``dist`` or a boundary-probe ``score``,
one value per 7-s clip edge j|j+1), the skim keeps clip 0 plus every clip j+1 whose score exceeds a
global threshold T (long_audio.inference.skim.keep_msclap, the MSCLAP skimming rule). For each target
rate R (seconds listened per 10 min) T is set by bisection so that the **Ego4D val** recordings
keep R / 600 of their audio in total; the same T is then applied to the evaluation recordings.

Writes <out>/r<R>.json = {uid: [kept 7-s clip indices]} (all --windows recordings) and
<out>/calibration.json (T, val rate, achieved rate per dataset). Feed the kept files to
run_selection_cells.py as ``skim7:<name>=<out>/r<R>.json``.

Usage:
    python scripts/selection/calibrate_skim7.py \\
        --val-scores R/msclap_embeddings_manifest_val/ego4d/scores.jsonl \\
        --scores R/msclap_embeddings_manifest/ego4d/scores.jsonl R/msclap_embeddings_manifest/egolife/scores.jsonl \\
        --val-windows W/ego4d_val.jsonl --windows W/ego4d_test.jsonl W/egolife.jsonl \\
        --rates 10 20 40 80 --out runs/paper-v1/skim7/cos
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

from long_audio.inference.skim import CLIP_S, keep_msclap, n_clips
from long_audio.selection.windows import read_windows


def load_edge_scores(paths: list[Path]) -> dict[str, np.ndarray]:
    out = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["uid"]] = np.asarray(r["dist"] if "dist" in r else r["score"], dtype=float)
    return out


def durations(window_paths: list[Path]) -> dict[str, tuple[str, float]]:
    """uid -> (dataset, recording end) from the selection windows."""
    end, ds = defaultdict(float), {}
    for path in window_paths:
        for w in read_windows(path):
            end[w["uid"]] = max(end[w["uid"]], w["end_s"])
            ds[w["uid"]] = w["dataset"]
    return {u: (ds[u], e) for u, e in end.items()}


def kept_clips(score: np.ndarray, thr: float, dur: float) -> list[int]:
    return keep_msclap(score, thr, n_clips(dur))


def kept_seconds(kept: list[int], dur: float) -> float:
    return sum(min(CLIP_S * (k + 1), dur) - CLIP_S * k for k in kept)


def rate(uids, scores, durs, thr) -> float:
    """Seconds listened per 10 min over the given recordings."""
    tot = sum(durs[u][1] for u in uids)
    return 600.0 * sum(kept_seconds(kept_clips(scores[u], thr, durs[u][1]), durs[u][1]) for u in uids) / tot


def calibrate(uids, scores, durs, target: float, iters: int = 60) -> float:
    allv = np.concatenate([scores[u] for u in uids])
    lo, hi = float(allv.min()) - 1e-6, float(allv.max()) + 1e-6  # rate(lo) high, rate(hi) low
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rate(uids, scores, durs, mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--val-scores", type=Path, nargs="+", required=True)
    p.add_argument("--scores", type=Path, nargs="+", required=True, help="Edge scores of the evaluation recordings.")
    p.add_argument("--val-windows", type=Path, required=True)
    p.add_argument("--windows", type=Path, nargs="+", required=True)
    p.add_argument("--rates", type=float, nargs="+", default=[10, 20, 40, 80])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    vs, vd = load_edge_scores(args.val_scores), durations([args.val_windows])
    val_uids = sorted(u for u in vd if u in vs)
    if len(val_uids) < len(vd):
        print(f"WARN {len(vd) - len(val_uids)} val recordings have no scores", flush=True)
    es, ed = load_edge_scores(args.scores), durations(args.windows)
    missing = [u for u in ed if u not in es]
    if missing:
        raise SystemExit(f"{len(missing)} evaluation recordings have no scores, e.g. {missing[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)
    calib = {"val_recordings": len(val_uids), "rates": {}}
    for r in args.rates:
        thr = calibrate(val_uids, vs, vd, r)
        kept = {u: kept_clips(es[u], thr, ed[u][1]) for u in sorted(ed)}
        (args.out / f"r{r:g}.json").write_text(json.dumps(kept))
        by_ds = defaultdict(list)
        for u, (ds, _) in ed.items():
            by_ds[ds].append(u)
        achieved = {ds: rate(us, es, ed, thr) for ds, us in by_ds.items()}
        calib["rates"][f"{r:g}"] = {"threshold": thr, "val_rate": rate(val_uids, vs, vd, thr), "rate": achieved}
        print(f"R={r:g}: T={thr:.5f} val {calib['rates'][f'{r:g}']['val_rate']:.1f} s/10min; "
              + ", ".join(f"{ds} {v:.1f}" for ds, v in achieved.items()), flush=True)
    (args.out / "calibration.json").write_text(json.dumps(calib, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
