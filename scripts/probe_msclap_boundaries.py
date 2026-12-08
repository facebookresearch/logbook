# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Is GT boundary detection trainable on frozen MSCLAP clip embeddings?

Trains small probes on Ego4D train (eval-set filtered) to predict, at every
7-s clip boundary j|j+1 (t = 7(j+1) s), whether a GT label change lies within
+-``--tol-s`` (soft target = fraction of annotator passes with such a change).
Probes (embeddings ``--norm`` l2 / raw / zscore):

* ``linear-clip``  - logistic regression on [e_j, e_{j+1}] (no interaction);
* ``linear-pair``  - logistic regression on [e_j, e_{j+1}, |e_j - e_{j+1}|, e_j * e_{j+1}];
* ``conv-k9``      - Conv1d(1024->128, k=9) -> ReLU -> 128->1 head: 10-clip (~70 s) context;
* ``conv-dil``     - 1x1 proj + residual k=5 convs, dilation 1,2,4,8 -> 61 clips (~7 min);
* ``conv-dil16`` / ``conv-dil32`` - dilations up to 16 / 32 -> 125 / 253 clips (~15 / ~30 min).

``--causal``: convs are left-padded only and the score for edge j|j+1 uses
clips <= j+1 -- the information available when a snapshot would be taken at
7(j+2) s. Non-causal convs are centred (half the context is future audio).
The linear probes only see clips j, j+1, so they are causal either way.

Model selection on Ego4D val (best epoch by val grid-AUC). Reported on train / val /
Ego4D test (the 149-video eval set) and zero-shot on EgoLife, with the same
diagnostics as msclap_boundary.ipynb Plot 8: AUC (max score within +-21 s of a
GT change vs random points > 150 s away) and macro bF1 (150 s tolerance) when
firing as many boundaries as GT changes, vs evenly spaced at matched counts --
both with one global threshold (``bF1``) and with a per-video budget at the GT
rate picked by peak-picking (``bF1_peaks``, NMS 150 s). Headline metric
``grid_auc``: the GT labels come from ~5-min summary windows (Ego4D slices,
boundary at the middle of the 30-s overlap; EgoLife 300-s summaries), so each
window boundary is a candidate and the question is whether the label changes
there; score = max probe output within +-150 s of the window boundary.

Usage (CPU is fine: windowed mini-batches, ~minutes; --device cuda on a GPU host):
    python scripts/probe_msclap_boundaries.py \\
        --emb-root runs/logbook-v1-20261019T212519Z/msclap_embeddings_manifest \\
        --train-root runs/logbook-v1-20261019T212519Z/msclap_embeddings_manifest_train \\
        --val-root runs/logbook-v1-20261019T212519Z/msclap_embeddings_manifest_val \\
        --out runs/logbook-v1-20261019T212519Z/msclap_probe/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.datasets.ego4d import Ego4DDataset
from long_audio.eval.metrics import boundary_f1
from long_audio.eval.segmentation import get_adapter
from long_audio.eval.segmentation.aggregate import actions_to_eval_events, clip_predictions

CLIP_S = 7.0


# ---- data --------------------------------------------------------------------
def _gt_changes(actions):
    ev = sorted(actions_to_eval_events(actions), key=lambda e: e["start"])
    return [b["start"] for a, b in zip(ev, ev[1:]) if a["label"] != b["label"]]


def _window_boundaries(raw_pass):
    """[(t, label_changes)] at every GT summary-window boundary of one pass."""
    wins = sorted(raw_pass.get("slices") or raw_pass.get("summaries") or [], key=lambda w: float(w["start"]))
    acts = sorted(raw_pass["actions"], key=lambda a: float(a["start"]))

    def label_at(t):
        return next((a["event"] for a in acts if float(a["start"]) <= t < float(a["end"])), None)

    out = []
    for prev, cur in zip(wins, wins[1:]):
        b = 0.5 * (float(cur["start"]) + float(prev["end"]))  # middle of any overlap
        lo, hi = label_at(b - 1.0), label_at(b + 1.0)
        if lo is not None and hi is not None:
            out.append((b, lo != hi))
    return out


def _video(uid, emb, duration, raw_passes, tol_s):
    """``emb``: path to a (n_clips, d) .npy, or the array itself."""
    e = (np.load(emb) if isinstance(emb, (str, Path)) else np.asarray(emb)).astype(np.float32)
    passes = {p: d["actions"] for p, d in raw_passes.items() if d.get("actions")}
    t = CLIP_S * (np.arange(len(e) - 1) + 1)
    y = np.mean([[any(abs(ti - c) <= tol_s for c in _gt_changes(a)) for ti in t]
                 for a in passes.values()], axis=0).astype(np.float32)
    windows = [wb for p, d in raw_passes.items() if d.get("actions") for wb in _window_boundaries(d)]
    return {"uid": uid, "emb_raw": e, "y": y, "duration": duration, "passes": passes, "windows": windows}


def load_ego4d_split(split, emb_root, tol_s, manifest):
    videos = Ego4DDataset.eval_set(manifest, split=split).videos
    return [_video(v["uid"], emb_root / "ego4d" / "embeddings" / f"{v['uid']}.npy",
                   float(v["duration"]), v["passes"], tol_s) for v in videos]


def load_eval_set(name, emb_root, tol_s, manifest_path):
    adapter = get_adapter(name)
    manifest = adapter.load_manifest(manifest_path)
    raw = {v["uid"]: v for v in manifest["videos"]}
    return [_video(uid, emb_root / name / "embeddings" / f"{uid}.npy", float(raw[uid]["duration"]),
                   raw[uid]["passes"], tol_s) for uid in adapter.all_eval_uids(manifest_path)]


def load_sins(npz_path, manifest_path, tol_s):
    """SINS as an extra zero-shot eval set: one 149-h recording, acoustic-aligned GT."""
    acts = json.loads(Path(manifest_path).read_text())["annotations"]
    return [_video("sins", np.load(npz_path)["embeddings"], max(float(a["end"]) for a in acts),
                   {"1": {"actions": acts}}, tol_s)]


def apply_norm(sets, mode, train_key="ego4d_train"):
    """Set v["emb"] for every video: per-clip L2, raw, or z-score with train statistics."""
    if mode == "zscore":
        allv = np.concatenate([v["emb_raw"] for v in sets[train_key]])
        mu, sd = allv.mean(0), allv.std(0) + 1e-6
    for vids in sets.values():
        for v in vids:
            e = v["emb_raw"]
            if mode == "l2":
                e = e / np.linalg.norm(e, axis=1, keepdims=True)
            elif mode == "zscore":
                e = (e - mu) / sd
            v["emb"] = e.astype(np.float32)


# ---- probes ------------------------------------------------------------------
class LinearClip(nn.Module):
    def __init__(self, d, causal=False):
        super().__init__()
        self.fc = nn.Linear(2 * d, 1)

    def forward(self, e):  # e: (B, L, d) -> (B, L-1)
        return self.fc(torch.cat([e[:, :-1], e[:, 1:]], -1)).squeeze(-1)


class LinearPair(nn.Module):
    def __init__(self, d, causal=False):
        super().__init__()
        self.fc = nn.Linear(4 * d, 1)

    def forward(self, e):
        a, b = e[:, :-1], e[:, 1:]
        return self.fc(torch.cat([a, b, (a - b).abs(), a * b], -1)).squeeze(-1)


def _pad(k, dilation, causal):
    """Left-only (causal) or centred zero padding keeping the sequence length."""
    total = dilation * (k - 1)
    return nn.ConstantPad1d((total, 0) if causal else (total // 2, total - total // 2), 0.0)


class _EdgeHead(nn.Module):
    """Per-clip features (B, h, L) -> per-edge logits (B, L-1).

    Causal: edge j|j+1 reads the feature at clip j+1 (which only saw clips <= j+1).
    Centred: edge j|j+1 combines the features at clips j and j+1 (k=2 conv).
    """

    def __init__(self, h, causal):
        super().__init__()
        self.causal = causal
        self.conv = nn.Conv1d(h, 1, 1 if causal else 2)

    def forward(self, x):
        return (self.conv(x[:, :, 1:]) if self.causal else self.conv(x)).squeeze(1)


class ConvK9(nn.Module):
    def __init__(self, d, h=128, k=9, p_drop=0.2, causal=False):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p_drop), _pad(k, 1, causal), nn.Conv1d(d, h, k), nn.ReLU(),
                                 nn.Dropout(p_drop))
        self.head = _EdgeHead(h, causal)

    def forward(self, e):
        return self.head(self.net(e.transpose(1, 2)))


class ConvDilated(nn.Module):
    def __init__(self, d, h=128, k=5, dilations=(1, 2, 4, 8), p_drop=0.2, causal=False):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(p_drop), nn.Conv1d(d, h, 1))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.ReLU(), _pad(k, dl, causal), nn.Conv1d(h, h, k, dilation=dl)) for dl in dilations)
        self.out = nn.Sequential(nn.ReLU(), nn.Dropout(p_drop))
        self.head = _EdgeHead(h, causal)

    def forward(self, e):
        x = self.inp(e.transpose(1, 2))
        for blk in self.blocks:
            x = x + blk(x)
        return self.head(self.out(x))


PROBES = {
    "linear-clip": (LinearClip, {}),
    "linear-pair": (LinearPair, {}),
    "conv-k9": (ConvK9, {}),
    "conv-dil": (ConvDilated, {"dilations": (1, 2, 4, 8)}),
    "conv-dil16": (ConvDilated, {"dilations": (1, 2, 4, 8, 16)}),
    "conv-dil32": (ConvDilated, {"dilations": (1, 2, 4, 8, 16, 32)}),
}


# ---- diagnostics (as msclap_boundary.ipynb Plot 8) -----------------------------
def _events(bounds, duration):
    edges = [0.0, *sorted(b for b in bounds if 0.0 < b < duration), duration]
    return [{"label": ("other", "leisure")[i % 2], "start": s, "end": e}
            for i, (s, e) in enumerate(zip(edges[:-1], edges[1:]))]


def _macro_bf1(videos, bounds):
    f1s = []
    for v, b in zip(videos, bounds):
        for acts in v["passes"].values():
            gend = max(float(a["end"]) for a in acts)
            gt = clip_predictions(actions_to_eval_events(acts), gend)
            pred = clip_predictions(_events(b, v["duration"]), gend)
            f1s.append(boundary_f1(pred, gt, tolerance_s=150.0, duration_s=gend)["f1"])
    return float(np.mean(f1s))


def diagnostics(videos, scores, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for v, d in zip(videos, scores):
        cand = CLIP_S * (np.arange(len(d)) + 1)
        changes = _gt_changes(next(iter(v["passes"].values())))
        for t in changes:
            w = np.abs(cand - t) <= 21
            if w.any():
                pos.append(d[w].max())
        n_neg = max(3, len(changes)) * (20 if len(videos) == 1 else 1)  # single long recording (SINS)
        for t in rng.uniform(150, v["duration"] - 150, size=n_neg):
            w = np.abs(cand - t) <= 21
            if w.any() and all(abs(t - x) > 150 for x in changes):
                neg.append(d[w].max())
    pos, neg = np.asarray(pos), np.asarray(neg)
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    n_gt = sum(len(_gt_changes(next(iter(v["passes"].values())))) for v in videos)
    thr = np.sort(np.concatenate(scores))[-n_gt]
    bounds = [list(CLIP_S * (np.flatnonzero(d >= thr) + 1)) for d in scores]
    uniform = [[v["duration"] * k / (len(b) + 1) for k in range(1, len(b) + 1)] for v, b in zip(videos, bounds)]
    # Per-video budget: k_v boundaries at the GT rate, picked as score peaks >= 150 s
    # apart (greedy NMS) -- removes the cross-video allocation effect of one threshold.
    total_s = sum(v["duration"] for v in videos)
    peaks, uniform_k = [], []
    for v, d in zip(videos, scores):
        k = max(1, round(n_gt * v["duration"] / total_s))
        cand = CLIP_S * (np.arange(len(d)) + 1)
        chosen = []
        for j in np.argsort(-d):
            if all(abs(cand[j] - c) >= 150.0 for c in chosen):
                chosen.append(cand[j])
                if len(chosen) == k:
                    break
        peaks.append(chosen)
        uniform_k.append([v["duration"] * i / (k + 1) for i in range(1, k + 1)])
    return {"auc": auc, "bF1": _macro_bf1(videos, bounds), "uniform_bF1": _macro_bf1(videos, uniform),
            "bF1_peaks": _macro_bf1(videos, peaks), "uniform_bF1_peaks": _macro_bf1(videos, uniform_k)}


def _auc(pos, neg):
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def grid_auc(videos, scores, half_s=150.0):
    """AUC over GT summary-window boundaries: does the label change there?"""
    pos, neg = [], []
    for v, d in zip(videos, scores):
        cand = CLIP_S * (np.arange(len(d)) + 1)
        for b, changed in v["windows"]:
            w = np.abs(cand - b) <= half_s
            if w.any():
                (pos if changed else neg).append(d[w].max())
    return _auc(np.asarray(pos), np.asarray(neg)), len(pos), len(pos) + len(neg)


def clip_auc(videos, scores):
    """Plain per-boundary ROC AUC against the hard target (y > 0)."""
    y = np.concatenate([v["y"] > 0 for v in videos])
    s = np.concatenate(scores)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---- training ------------------------------------------------------------------
@torch.no_grad()
def predict(model, videos, device="cpu"):
    model.eval()
    return [torch.sigmoid(model(torch.from_numpy(v["emb"])[None].to(device)))[0].cpu().numpy()
            for v in videos]


def _windows(videos, length):
    """Cut videos into windows of ``length`` clips (zero-padded, with a target mask)."""
    d = videos[0]["emb"].shape[1]
    emb, y, mask = [], [], []
    for v in videos:
        for s in range(0, len(v["emb"]) - 1, length - 1):
            e = v["emb"][s:s + length]
            t = v["y"][s:s + length - 1]
            pe = np.zeros((length, d), np.float32)
            pe[:len(e)] = e
            pt, pm = np.zeros(length - 1, np.float32), np.zeros(length - 1, np.float32)
            pt[:len(t)], pm[:len(t)] = t, 1.0
            emb.append(pe), y.append(pt), mask.append(pm)
    return torch.from_numpy(np.stack(emb)), torch.from_numpy(np.stack(y)), torch.from_numpy(np.stack(mask))


def train_probe(name, train, val, *, epochs, lr, wd, seed, device, window, batch_size, causal):
    torch.manual_seed(seed)
    cls, kw = PROBES[name]
    model = cls(train[0]["emb"].shape[1], causal=causal, **kw).to(device)
    E, Y, M = (t.to(device) for t in _windows(train, window))
    pos_weight = ((1 - Y) * M).sum() / (Y * M).sum().clamp_min(1e-6)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    best = (-1.0, None, -1)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(E), generator=g).split(batch_size):
            idx = idx.to(device)
            loss = (loss_fn(model(E[idx]), Y[idx]) * M[idx]).sum() / M[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_auc = grid_auc(val, predict(model, val, device))[0]
        if val_auc > best[0]:
            best = (val_auc, {k: t.clone() for k, t in model.state_dict().items()}, ep)
        print(f"  [{name}] epoch {ep + 1}/{epochs} val grid-AUC={val_auc:.3f}", flush=True)
    model.load_state_dict(best[1])
    return model, best[2]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--emb-root", type=Path, required=True, help="Ego4D test + EgoLife embeddings root.")
    p.add_argument("--train-root", type=Path, required=True)
    p.add_argument("--val-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probes", nargs="+", default=list(PROBES))
    p.add_argument("--tol-s", type=float, default=21.0, help="Positive if a GT change is within this many s.")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--window", type=int, default=512, help="Training window length (clips).")
    p.add_argument("--causal", action="store_true", help="Left-padded convs; edge j|j+1 sees clips <= j+1.")
    p.add_argument("--norm", choices=["l2", "raw", "zscore"], default="l2")
    p.add_argument("--sins-npz", type=Path, default=REPO_ROOT / "runs/msclap_embeddings/sins_7s.npz",
                   help="SINS embeddings for zero-shot eval (empty string to skip).")
    p.add_argument("--sins-manifest", type=Path, default=REPO_ROOT / "datasets/SINS/manifest.json")
    p.add_argument("--save-scores", type=Path, default=None,
                   help="Write <dir>/<probe>/<set>.jsonl ({uid, score}: sigmoid per clip edge j|j+1, "
                        "t = 7(j+1) s) and <dir>/<probe>/model.pt for the selected epoch.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ego4d-manifest", type=Path, default=get_adapter("ego4d").default_manifest_path)
    p.add_argument("--egolife-manifest", type=Path, default=get_adapter("egolife").default_manifest_path)
    args = p.parse_args()

    sets = {
        "ego4d_train": load_ego4d_split("train", args.train_root, args.tol_s, args.ego4d_manifest),
        "ego4d_val": load_ego4d_split("val", args.val_root, args.tol_s, args.ego4d_manifest),
        "ego4d_test": load_eval_set("ego4d", args.emb_root, args.tol_s, args.ego4d_manifest),
        "egolife": load_eval_set("egolife", args.emb_root, args.tol_s, args.egolife_manifest),
        **({"sins": load_sins(args.sins_npz, args.sins_manifest, args.tol_s)} if args.sins_npz else {}),
    }
    apply_norm(sets, args.norm)
    for k, vids in sets.items():
        y = np.concatenate([v["y"] for v in vids])
        nw = sum(len(v["windows"]) for v in vids)
        nc = sum(c for v in vids for _, c in v["windows"])
        print(f"{k}: {len(vids)} videos, {len(y)} clip edges (positive rate {np.mean(y > 0):.3f}), "
              f"{nw} window boundaries ({nc / max(nw, 1):.2f} with a label change)", flush=True)

    from long_audio.boundary.msclap_score import pooled_boundary_distance
    results = {"msclap-k45 (untrained)": {}}
    for k, vids in sets.items():
        sc = [pooled_boundary_distance(v["emb_raw"], K=45, pool="avg") for v in vids]
        r = {"clip_auc": clip_auc(vids, sc), **diagnostics(vids, sc)}
        if any(v["windows"] for v in vids):
            r["grid_auc"] = grid_auc(vids, sc)[0]
        results["msclap-k45 (untrained)"][k] = r
        print(f"[msclap-k45 untrained] {k:12s} grid-AUC={r.get('grid_auc', float('nan')):.3f} "
              f"AUC@GT={r['auc']:.3f} bF1-peaks={r['bF1_peaks']:.3f}", flush=True)
    for name in args.probes:
        model, best_ep = train_probe(name, sets["ego4d_train"], sets["ego4d_val"],
                                     epochs=args.epochs, lr=args.lr, wd=args.wd, seed=args.seed,
                                     device=args.device, window=args.window, batch_size=args.batch_size,
                                     causal=args.causal)
        results[name] = {"best_epoch": best_ep + 1}
        if args.save_scores:
            (args.save_scores / name).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_scores / name / "model.pt")
        for k, vids in sets.items():
            scores = predict(model, vids, args.device)
            if args.save_scores:
                with (args.save_scores / name / f"{k}.jsonl").open("w") as f:
                    for v, sc in zip(vids, scores):
                        f.write(json.dumps({"uid": v["uid"], "score": [round(float(x), 5) for x in sc]}) + "\n")
            g, n_pos, n_all = grid_auc(vids, scores) if any(v["windows"] for v in vids) else (float("nan"), 0, 0)
            results[name][k] = {"grid_auc": g, "grid_n_change": n_pos, "grid_n": n_all,
                                "clip_auc": clip_auc(vids, scores), **diagnostics(vids, scores)}
            r = results[name][k]
            print(f"[{name}] {k:12s} grid-AUC={g:.3f} clip-AUC={r['clip_auc']:.3f} AUC@GT={r['auc']:.3f} "
                  f"bF1-peaks={r['bF1_peaks']:.3f} (uniform {r['uniform_bF1_peaks']:.3f})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "results": results},
                                   indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
