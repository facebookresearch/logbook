# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Train a caption-selection scorer on multi-budget rollouts (selection v2).

Data: generate_rollouts.py --budgets ... --with-description rows (kind "random") and the
matching desc_reward.py ``.desc.jsonl`` rows (same line order). Reward per subset:
  facc  frame accuracy
  desc  window description F1
  mix   facc + lambda * desc, lambda = within-group SD(facc) / SD(desc) on the training
        rollouts (equal weight after standardising) unless --lam is given
Model (``--model``):
  text      ModernBERT-large over the window's captions + linear head (v1 reference)
  audio-bi  MSCLAP-2023 (HTSAT, STFT hop 441) on each caption's 10-s audio + 2-layer
            bidirectional transformer over the window + linear head, fully fine-tuned
  audio-none same encoder, per-chunk MLP head (no cross-chunk context)
Loss: length-surrogate prediction x(S) @ u, centred MSE with one centring group per
(window, budget). Checkpoint selection: mean per-(window, budget) Spearman of predicted vs
actual subset rewards on val. Writes <out>/{model.pt, metrics.json, scores.jsonl}.

Usage (one GPU):
    python scripts/selection/train_scorer.py --model audio-bi --reward mix \\
        --train W/ego4d_train.jsonl:R/v2/ego4d_train.jsonl --val W/ego4d_val.jsonl:R/v2/ego4d_val.jsonl \\
        --score-windows W/ego4d_test.jsonl W/egolife.jsonl --out R/v2/models/audio-bi_mix
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import queue
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.additive import centered_r2, grouped_centered_loss, length_matrix, subset_matrix
from long_audio.selection.windows import read_windows


def load_split(spec: str):
    """'windows.jsonl:rollouts.jsonl' -> [(window, subsets, budgets, facc, desc)] (random rows only)."""
    wpath, rpath = spec.split(":", 1)
    windows = {w["window_id"]: w for w in read_windows(wpath)}
    rows = [json.loads(l) for l in Path(rpath).read_text().splitlines() if l.strip()]
    dpath = Path(rpath).with_suffix(".desc.jsonl")
    desc = [json.loads(l) for l in dpath.read_text().splitlines() if l.strip()] if dpath.exists() else None
    if desc is not None:
        assert len(desc) == len(rows), (len(desc), len(rows))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["kind"] == "random":
            by[r["window_id"]].append((r["subset"], r["budget"], r["reward"],
                                       desc[i]["desc_f1"] if desc is not None else float("nan")))
    out = []
    for wid, rs in by.items():
        sub, bud, fa, de = zip(*rs)
        out.append((windows[wid], list(sub), np.array(bud), np.array(fa), np.array(de)))
    return out


def within_sd(data, idx):
    v = []
    for d in data:
        for b in np.unique(d[2]):
            m = d[2] == b
            if m.sum() > 1:
                v.append(np.var(d[idx][m]))
    return float(np.sqrt(np.mean(v)))


def build_model(kind: str, device: str):
    if kind == "text":
        from long_audio.selection.additive import AdditiveScorer, CaptionEncoder
        model = AdditiveScorer(CaptionEncoder())
        enc, head = list(model.encoder.parameters()), list(model.head.parameters())
    else:
        from long_audio.selection.audio_scorer import AudioChunkScorer, load_msclap_encoder
        encoder, dim = load_msclap_encoder(hop=441)
        model = AudioChunkScorer(encoder, dim, context=kind.split("-", 1)[1])
        enc, head = list(model.encoder_parameters()), model.head_parameters()
    return model.to(device), enc, head


class Prefetcher:
    """Loads window inputs (caption strings or 10-s audio chunks) in background threads."""

    def __init__(self, kind: str, n_threads: int = 6):
        self.kind, self.n_threads = kind, n_threads

    def load(self, w):
        if self.kind == "text":
            return [c["description"] for c in w["captions"]]
        from long_audio.selection.audio_scorer import window_chunks
        return torch.from_numpy(window_chunks(w))

    def iterate(self, windows):
        q, it, lock = queue.Queue(maxsize=16), iter(enumerate(windows)), threading.Lock()
        results, done = {}, threading.Event()

        def worker():
            while True:
                with lock:
                    nxt = next(it, None)
                if nxt is None:
                    return
                i, w = nxt
                q.put((i, self.load(w)))

        ts = [threading.Thread(target=worker, daemon=True) for _ in range(self.n_threads)]
        for t in ts:
            t.start()
        for k in range(len(windows)):
            while k not in results:
                i, x = q.get()
                results[i] = x
            yield windows[k], results.pop(k)
        done.set()


def scores(model, kind, x, device):
    if kind == "text":
        return model(x).float()
    return model(x.to(device, non_blocking=True)).float()


@torch.no_grad()
def evaluate(model, kind, data, rewards, device, pf):
    model.eval()
    preds, targets = [], []
    for (w, x_in), (d, r) in zip(pf.iterate([d[0] for d in data]), zip(data, rewards)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=kind == "text" and device == "cuda"):
            u = scores(model, kind, x_in, device)
        p = (d[5].to(device) @ u).cpu().numpy()
        for b in np.unique(d[2]):
            m = d[2] == b
            preds.append(p[m])
            targets.append(r[m])
    return centered_r2(preds, targets)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", choices=["text", "audio-bi", "audio-causal", "audio-none"], required=True)
    p.add_argument("--design", choices=["length", "indicator", "mean"], default="length",
                   help="Subset reward = length-weighted sum of item scores (skim selection), plain sum "
                        "(snapshots: a snapshot adds information locally, it does not stand in for a stretch), "
                        "or equal-weight mean over the kept clips (ablation: no length reweighting).")
    p.add_argument("--loss", choices=["centered", "plain"], default="centered",
                   help="centered: MSE after de-meaning predicted and actual rewards per (window, budget) group; "
                        "plain: MSE on the raw subset rewards (ablation).")
    p.add_argument("--reward", choices=["facc", "desc", "mix"], required=True)
    p.add_argument("--lam", type=float, default=None, help="Desc weight for --reward mix (default: SD ratio).")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--score-windows", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-windows", type=int, default=8)
    p.add_argument("--lr-encoder", type=float, default=None, help="Default 2e-5 text / 1e-5 audio.")
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--max-train-windows", type=int, default=None, help="Subsample (smoke runs).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train, val = load_split(args.train), load_split(args.val)
    if args.max_train_windows:
        train = random.Random(args.seed).sample(train, min(args.max_train_windows, len(train)))
        val = val[: max(20, args.max_train_windows // 4)]
    sd_f, sd_d = within_sd(train, 3), (within_sd(train, 4) if args.reward != "facc" else float("nan"))
    lam = args.lam if args.lam is not None else (sd_f / sd_d if args.reward == "mix" else None)

    def reward(d):
        return {"facc": d[3], "desc": d[4], "mix": d[3] + (lam or 0.0) * d[4]}[args.reward]

    for split in (train, val):
        for i, d in enumerate(split):
            if args.design == "length":
                x = length_matrix(d[0], d[1])
            else:
                x = subset_matrix(d[1], len(d[0]["captions"]))
                if args.design == "mean":
                    x = x / x.sum(1, keepdim=True).clamp(min=1)
            split[i] = d + (x,)
    r_train = [torch.tensor(reward(d), dtype=torch.float32) for d in train]
    r_val = [reward(d) for d in val]
    print(f"train {len(train)} windows ({sum(len(d[1]) for d in train)} subsets), val {len(val)}; "
          f"within-SD facc {sd_f:.4f} desc {sd_d:.4f} lam {lam}", flush=True)

    model, enc_params, head_params = build_model(args.model, device)
    lr_enc = args.lr_encoder or (2e-5 if args.model == "text" else 1e-5)
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr_enc}, {"params": head_params, "lr": args.lr_head}],
                            weight_decay=0.01)
    pf = Prefetcher(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    history, best, bad = [], (-float("inf"), -1), 0
    rng = random.Random(args.seed)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        t0, tot, k = time.time(), 0.0, 0
        opt.zero_grad()
        for (w, x_in), i in zip(pf.iterate([train[i][0] for i in order]), order):
            d = train[i]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.model == "text" and device == "cuda"):
                u = scores(model, args.model, x_in, device)
            if args.loss == "centered":
                loss = grouped_centered_loss(u, d[5].to(device), r_train[i].to(device),
                                             torch.as_tensor(d[2], device=device))
            else:
                loss = (d[5].to(device) @ u - r_train[i].to(device)).pow(2).mean()
            loss = loss / args.batch_windows
            loss.backward()
            tot += float(loss) * args.batch_windows
            k += 1
            if k % args.batch_windows == 0:
                opt.step()
                opt.zero_grad()
        opt.step()
        opt.zero_grad()
        m = evaluate(model, args.model, val, r_val, device, pf)
        rec = {"epoch": ep, "train_loss": tot / len(order), **{f"val_{a}": b for a, b in m.items()},
               "sec": time.time() - t0}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if m["spearman"] > best[0]:
            best, bad = (m["spearman"], ep), 0
            torch.save(model.state_dict(), args.out / "model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break
    (args.out / "metrics.json").write_text(json.dumps(
        {"config": {k: str(v) for k, v in vars(args).items()}, "lam": lam, "sd_facc": sd_f, "sd_desc": sd_d,
         "best_epoch": best[1], "best_val_spearman": best[0], "history": history}, indent=2))

    model.load_state_dict(torch.load(args.out / "model.pt", map_location=device))
    model.eval()
    with torch.no_grad(), (args.out / "scores.jsonl").open("w") as f:
        for path in args.score_windows:
            ws = read_windows(path)
            for w, x_in in pf.iterate(ws):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.model == "text" and device == "cuda"):
                    u = scores(model, args.model, x_in, device)
                f.write(json.dumps({"window_id": w["window_id"], "scores": [round(float(v), 6) for v in u]}) + "\n")
    print(f"best epoch {best[1]} val spearman {best[0]:.4f} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
