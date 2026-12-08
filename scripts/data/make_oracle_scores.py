# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Write GT-change oracle "scores" and snapshot times for Ego4D / EgoLife.

The oracle knows where the GT label changes (see long_audio.boundary.oracle).
Outputs under ``--output-root/<dataset>/``:

* ``scores.jsonl`` + ``meta.json`` -- MSCLAP-format novelty on the manifest 7-s
  grid with ``dist[floor(c/7) - 1] = 1`` per change c (else 0). Use at threshold
  0.5 with ``run_skim.py --skim-msclap ... --skim-label oracle-change`` or
  ``run_cascade.py --visual-cadence-dynamic``.
* ``snapshot_times_n{N}.json`` -- {uid: [t_s, ...]}: t=0 anchor and the
  perfect-MSCLAP firing time 7(floor(c/7)+1) per change, each followed by up to
  N-1 snapshots every ``--gap-s`` before the next change. For
  ``run_cascade.py --visual-snapshot-times``.

GT changes come from one annotator pass (Ego4D: pass 1 by default; EgoLife has
one), so the other Ego4D pass stays label noise the oracle does not know.

Usage:
    python scripts/data/make_oracle_scores.py \\
        --output-root runs/logbook-v1-20261019T212519Z/oracle_scores
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.boundary.oracle import gt_change_times, oracle_dist, oracle_snapshot_times
from long_audio.eval.segmentation import get_adapter
from long_audio.inference.skim import n_clips


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["ego4d", "egolife"])
    p.add_argument("--pass", dest="pass_key", default=None,
                   help="Annotator pass to take GT changes from (default: the first, e.g. '1').")
    p.add_argument("--snapshot-n", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--gap-s", type=float, default=30.0)
    args = p.parse_args()

    for name in args.datasets:
        adapter = get_adapter(name)
        manifest = adapter.load_manifest(adapter.default_manifest_path)
        raw = {v["uid"]: v for v in manifest["videos"]}
        out = args.output_root / name
        out.mkdir(parents=True, exist_ok=True)
        snaps = {n: {} for n in args.snapshot_n}
        n_changes = 0
        total_s = 0.0
        with (out / "scores.jsonl").open("w") as f:
            for uid in adapter.all_eval_uids(adapter.default_manifest_path):
                v = raw[uid]
                key = args.pass_key or sorted(k for k, d in v["passes"].items() if d.get("actions"))[0]
                changes = gt_change_times(v["passes"][key]["actions"])
                duration = float(v["duration"])
                dist = oracle_dist(changes, n_clips(duration))
                f.write(json.dumps({"uid": uid, "pass": key, "n_changes": len(changes),
                                    "dist": [float(x) for x in dist]}) + "\n")
                for n in args.snapshot_n:
                    snaps[n][uid] = oracle_snapshot_times(changes, duration, n=n, gap_s=args.gap_s)
                n_changes += len(changes)
                total_s += duration
        (out / "meta.json").write_text(json.dumps({
            "dataset": name, "stride_s": 7, "grid": "manifest",
            "oracle": "gt_label_change", "pass": args.pass_key or "first",
            "rule": "dist[floor(c/7) - 1] = 1 per GT change c (clip where the event starts)",
        }, indent=2))
        for n, times in snaps.items():
            (out / f"snapshot_times_n{n}.json").write_text(json.dumps(times))
            n_snap = sum(map(len, times.values()))
            print(f"[oracle] {name} n={n}: {n_snap} snapshots, {600 * n_snap / total_s:.2f} per 10 min")
        print(f"[oracle] {name}: {len(snaps[args.snapshot_n[0]])} videos, {n_changes} GT changes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
