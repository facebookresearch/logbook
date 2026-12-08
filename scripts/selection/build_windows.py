# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Build 10-min caption-selection windows from 10-s AF3 Stage-A captions.

Sets (eval-set filtered videos that have captions):
  ego4d_train / ego4d_val -- runs/cascA_inference/af3-hf/ego4d/{train,val}/<uid>/
  ego4d_test / egolife    -- runs/logbook-v1-20261019T212519Z/cascA_af3-hf/<ds>/<uid>/
Writes <out>/<set>.jsonl (one window per line, see long_audio.selection.windows).

Usage:
    python scripts/selection/build_windows.py --out runs/selection-v1/windows
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.windows import build_windows, load_captions

EGO4D_MANIFEST = REPO_ROOT / "long_audio/datasets/ego4d/annotated_manifest.json"
EGOLIFE_MANIFEST = REPO_ROOT / "datasets/egolife/manifest.json"
LOGBOOK = REPO_ROOT / "runs/logbook-v1-20261019T212519Z/cascA_af3-hf"
SETS = {
    "ego4d_train": ("ego4d", "train", REPO_ROOT / "runs/cascA_inference/af3-hf/ego4d/train"),
    "ego4d_val": ("ego4d", "val", REPO_ROOT / "runs/cascA_inference/af3-hf/ego4d/val"),
    "ego4d_test": ("ego4d", "test", LOGBOOK / "ego4d"),
    "egolife": ("egolife", None, LOGBOOK / "egolife"),
}


def _videos(dataset: str, split: str | None) -> list[dict]:
    if dataset == "ego4d":
        from long_audio.datasets.ego4d import Ego4DDataset
        return Ego4DDataset.eval_set(EGO4D_MANIFEST, split=split).videos
    from long_audio.datasets.egolife.dataset import EgoLifeDataset
    return EgoLifeDataset.eval_set(EGOLIFE_MANIFEST).videos


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", default=list(SETS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        dataset, split, root = SETS[name]
        n_vid = n_missing = 0
        windows = []
        for v in _videos(dataset, split):
            cap_path = root / v["uid"] / "af3-hf.descriptions.jsonl"
            if not cap_path.exists():
                n_missing += 1
                continue
            passes = {k: d["actions"] for k, d in v["passes"].items() if d.get("actions")}
            windows += build_windows(v["uid"], dataset, load_captions(cap_path), float(v["duration"]), passes)
            n_vid += 1
        with (args.out / f"{name}.jsonl").open("w") as f:
            for w in windows:
                f.write(json.dumps(w) + "\n")
        n_caps = np.array([len(w["captions"]) for w in windows])
        full = float(np.mean(n_caps == 60)) * 100
        print(f"{name}: {n_vid} videos ({n_missing} without captions), {len(windows)} windows; "
              f"captions/window median {np.median(n_caps):.0f} ({full:.0f}% full 60); "
              f"budget total {sum(w['budget'] for w in windows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
