# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Export everything the skimming paper's figures and tables need into paper/data/ (small, git-tracked files).

This is the only step that reads the raw runs (runs/...) and the dataset annotations; notebooks/skimming_summary.ipynb
reads paper/data/ only, so the paper's figures and tables can be redrawn from a plain checkout.

    python scripts/paper/collect.py            # runs/paper-v1/results.json from the evaluated cells
    python scripts/paper/export_paper_data.py  # -> paper/data/

Files written (all paths inside are relative to the repo root):
  results.json          one row per (cell, dataset): seconds listened, fAcc / dF1 (point, 95% bootstrap CI), evER, bF1,
                        and the commands that reproduce the row (scripts/paper/repro.py)
  raw_metrics.csv       full Logbook metric set of every paper run (+ minute-level no-skim); the full-results release
  cost_24h.json         PFLOPs per 24 h of audio per cell and component (scripts/paper/cost_24h.py)
  overlap.json          Jaccard overlap of kept clips between skim models (scripts/paper/overlap.py)
  headroom_{gemma,qwen}.json   validation reward of the top-B subsets (scripts/selection/headroom.py)
  human_ref.json        human reference and reference statistics, Logbook vs ours (tab:human)
  data_stats.json       recordings, hours, facts per 5 min, label shares per split (tab:stats)
  qwen_length.json      output length / segment length vs skimmed input, Casc. Gemma 4 vs E2E Qwen 3-o (fig:qwen-length)
  det_bf1.json          bF1 of the boundary detectors: best threshold and matched densities (fig:det-bf1)
  training.json         skim-model hyperparameters and best validation Spearman of the regression ablation
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.paper.repro import cell_dataset_dir, desc_name, find_root, parse_cell  # noqa: E402

RUNS = REPO_ROOT / "runs"
P = RUNS / "paper-v1"
LB1 = RUNS / "logbook-v1-20261019T212519Z"  # Logbook-v1 baselines: minute-level output, ten-minute chunks
OUT = REPO_ROOT / "paper/data"
DS = [("ego4d", "Ego4D"), ("egolife", "EgoLife")]
SYSTEMS = ["Casc. Gemma", "E2E Qwen", "Casc. Gemini", "E2E Gemini", "Casc. Luna"]
PAPER_NAME = {"Casc. Gemma": "Casc. Gemma 4", "E2E Qwen": "E2E Qwen 3-o", "Casc. Gemini": "Casc. Gemini 3.5",
              "E2E Gemini": "E2E Gemini 3.5", "Casc. Luna": "Casc. GPT 5.6"}
PREFIX = {"Casc. Gemma": "cascB_gemma4-31b", "E2E Qwen": "e2e_qwen3-omni", "Casc. Gemini": "cascB_gemini",
          "E2E Gemini": "e2e_gemini", "Casc. Luna": "cascB_luna"}
SEL_NAME = {"text": "text", "audio-bi": "contextual", "audio-none": "clip-wise"}
RAW_MAN = {"ego4d": REPO_ROOT / "long_audio/datasets/ego4d/annotated_manifest.json",
           "egolife": REPO_ROOT / "datasets/egolife/manifest.json"}
NOT_IN_PAPER = {"msclapnov", "uniform_backward"}  # older MSCLAP-novelty skim model, backward extension rule
COPY = ["cost_24h.json", "overlap.json", "headroom_gemma.json", "headroom_qwen.json"]


def rel(x):
    """Recursively make absolute repo paths in strings relative to the repo root."""
    if isinstance(x, str):
        return x.replace(f"{REPO_ROOT}/", "")
    if isinstance(x, list):
        return [rel(v) for v in x]
    if isinstance(x, dict):
        return {k: rel(v) for k, v in x.items()}
    return x


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(rel(obj), indent=1))
    print(f"wrote paper/data/{name}", flush=True)


def keepall_uids(ds: str) -> set:
    return {v["uid"] for v in json.loads((P / "cells/e2e_qwen3-omni_selfill-keepall" / ds / "run_index.json").read_text())["videos"]}


# ---------------------------------------------------------------- raw metrics (full-results CSV)

def _seg(path: Path) -> dict:
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    ma, mi = d.get("macro") or {}, d.get("micro") or {}
    return {"bF1": ma.get("boundary_f1"), "event_ER": ma.get("event_error_rate"), "frame_acc": mi.get("frame_accuracy"),
            "event_F1": ma.get("event_f1"), "bF1_micro": mi.get("boundary_f1")}


def _desc(paths, label) -> dict:
    c = {}
    for p in map(Path, paths):
        if p.exists():
            c = (json.loads(p.read_text()).get("cells") or {}).get(label) or {}
            if c:
                break
    if not c:
        return {}
    r, pr = (c.get("summary_recall") or {}).get("ratio"), (c.get("summary_precision") or {}).get("ratio")
    f1 = 2 * r * pr / (r + pr) if r is not None and pr is not None and r + pr > 0 else None
    return {"desc_recall": r, "desc_precision": pr, "desc_F1": f1,
            "moments_recall": (c.get("moments_recall") or {}).get("ratio"),
            "pct_redundant": (c.get("self_consistency") or {}).get("pct_redundant")}


def raw_paper(cell: str, ds: str) -> dict:
    prefix, pol, _ = parse_cell(cell)
    root = find_root(cell)
    d, dn = cell_dataset_dir(root, cell, prefix, pol, ds), desc_name(root, cell, prefix, pol, ds)
    return {**_seg(d / "eval_segmentation.json"), **_desc([root / "eval_descriptions" / ds / dn / "eval_descriptions.json"], dn)}


def raw_lb1(prefix: str, ds: str) -> dict:
    casc = prefix.startswith("cascB")
    d = LB1 / prefix / ("cascA_af3-hf" if casc else "") / ds
    lab = f"{prefix}__cascA_af3-hf" if casc else prefix
    e = LB1 / "eval_descriptions" / ds
    return {**_seg(d / "eval_segmentation.json"), **_desc([e / "eval_descriptions.json", e / lab / "eval_descriptions.json"], lab)}


def raw_metrics(rows: list) -> pd.DataFrame:
    raw = []
    for r in rows:
        if r.get("op") is None and r["method"] != "keepall":
            continue  # legacy selection-v1 B=4 cells (not in the paper)
        if r.get("op") == "16" or r["method"] in NOT_IN_PAPER:
            continue
        raw.append({"system": PAPER_NAME[r["system"]], "dataset": dict(DS)[r["dataset"]], "method": r["method"],
                    "op": r["op"], "listened_s": r["listened_s"], "cell": r["cell"], **raw_paper(r["cell"], r["dataset"])})
    for s in SYSTEMS:  # minute-level no-skim
        for dk, dl in DS:
            raw.append({"system": PAPER_NAME[s], "dataset": dl, "method": "keepall_minute", "op": None,
                        "listened_s": 600.0, "cell": f"{LB1.name}/{PREFIX[s]}", **raw_lb1(PREFIX[s], dk)})
    return pd.DataFrame(raw)


# ---------------------------------------------------------------- human reference and data statistics

LB1_HUMAN = {"recordings": 163, "bF1 (micro)": 0.460, "evER (macro)": 0.745, "fAcc (micro)": 0.646, "dR": 0.550, "dP": 0.550,
             "dF1": 0.550, "hit rate": 0.329, "redundancy": 0.227,
             "Ego4D events / 5 min": 0.57, "Ego4D event length (s)": 528, "EgoLife events / 5 min": 0.40,
             "EgoLife event length (s)": 754, "Ego4D facts / 5 min": 3.64, "EgoLife facts / 5 min": 48.67}  # Logbook paper


def ref_stats(ds: str):
    """Reference events per 5 min, mean event length (s; equal-label neighbours merged), facts per 5 min (pass 1)."""
    uids = keepall_uids(ds)
    n = dur = n_facts = 0
    lens = []
    for v in json.loads(RAW_MAN[ds].read_text())["videos"]:
        if v["uid"] not in uids:
            continue
        p = v["passes"]["1"]
        ev = []
        for a in sorted(p["actions"], key=lambda a: float(a["start"])):
            if ev and ev[-1][2] == a["event"]:
                ev[-1][1] = float(a["end"])
            else:
                ev.append([float(a["start"]), float(a["end"]), a["event"]])
        end = max(float(a["end"]) for a in p["actions"])
        n, dur = n + len(ev), dur + end
        lens += [e[1] - e[0] for e in ev]
        n_facts += sum(len(w.get("facts") or []) for w in (p.get("slices") or p.get("summaries") or []))
    return n / (dur / 300), float(np.mean(lens)), n_facts / (dur / 300)


def human_ref() -> dict:
    hb_seg = json.loads((P / "cells/cascB_gemini_selfill-keepall/cascA_af3-hf/ego4d/eval_segmentation.json").read_text())["human_baseline"]
    hb_desc = json.loads((P / "cells/eval_descriptions/ego4d/cascB_gemini_selfill-keepall__cascA_af3-hf/eval_descriptions.json")
                         .read_text())["human_baseline"]
    std = json.loads((LB1 / "human_baseline/ego4d/description.json").read_text())  # scripts/human_baseline.py, threshold 0.5
    lb1_rerun = json.loads((RUNS / "hb_logbook1_manifest/human_baseline/ego4d/description.json").read_text())
    r, pr = hb_desc["summary_recall"]["ratio"], hb_desc["summary_precision"]["ratio"]
    ours = {"recordings": hb_seg["n_videos"], "bF1 (micro)": hb_seg["micro"]["boundary_f1"],
            "evER (macro)": hb_seg["macro"]["event_error_rate"], "fAcc (micro)": hb_seg["micro"]["frame_accuracy"],
            "dR": r, "dP": pr, "dF1": 2 * r * pr / (r + pr), "hit rate": hb_desc["moments_recall"]["ratio"],
            "redundancy": hb_desc["self_consistency"]["pct_redundant"]}
    for ds, dl in DS:
        ev5, ln, f5 = ref_stats(ds)
        ours.update({f"{dl} events / 5 min": ev5, f"{dl} event length (s)": ln, f"{dl} facts / 5 min": f5})
    return {"logbook": LB1_HUMAN, "ours": ours,
            "checks": {"ours: redundancy (scripts/human_baseline.py)": std["self_consistency"]["pct_redundant"],
                       "logbook: redundancy (scripts/human_baseline.py on the Logbook manifest)":
                           lb1_rerun["self_consistency"]["pct_redundant"],
                       "logbook: hit rate (scripts/human_baseline.py on the Logbook manifest)":
                           lb1_rerun["moments_recall"]["ratio"]}}


LABELS = ["productive", "leisure", "food", "traveling", "purchasing", "other"]


def split_stats(manifest: Path, uids: set) -> dict:
    vids = [v for v in json.loads(manifest.read_text())["videos"] if v["uid"] in uids]
    share, dur, n_facts = {l: 0.0 for l in LABELS}, 0.0, 0
    for v in vids:
        p = v["passes"]["1"]
        dur += max(float(a["end"]) for a in p["actions"])
        for a in p["actions"]:
            share[a["event"]] = share.get(a["event"], 0.0) + float(a["end"]) - float(a["start"])
        n_facts += sum(len(w.get("facts") or []) for w in (p.get("slices") or p.get("summaries") or []))
    return {"recordings": len(vids), "hours": dur / 3600, "facts / 5 min": n_facts / (dur / 300),
            **{f"% {l}": 100 * share.get(l, 0.0) / dur for l in LABELS}}


def data_stats() -> dict:
    out = {}
    for sp in ("train", "val"):
        w = [json.loads(l) for l in (RUNS / f"selection-v1/windows/ego4d_{sp}.jsonl").open()]
        out[f"Ego4D {sp}"] = {**split_stats(RAW_MAN["ego4d"], {x["uid"] for x in w}), "windows": len(w)}
    for dk, dl in DS:
        out[f"{dl} test"] = split_stats(RAW_MAN[dk], keepall_uids(dk))
    return out


# ---------------------------------------------------------------- E2E Qwen 3-o output length

def qwen_length() -> dict:
    gem = RUNS / "selection-v2/rollouts/ego4d_val.jsonl"
    qwn = sorted((RUNS / "selection-v2-e2e-qwen/rollouts").glob("ego4d_val.shard*.jsonl.bak"))
    cap = 2048
    try:  # same tokenizer for both outputs, so lengths are comparable
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Omni-30B-A3B-Instruct", local_files_only=True)
        n_tokens, tokenizer = (lambda s: len(tok(s, add_special_tokens=False)["input_ids"])), "Qwen3-Omni"
    except Exception:
        n_tokens, tokenizer = (lambda s: round(len(s) / 3.4)), "chars / 3.4"

    def mmss(t):
        m, s = str(t).split(":")[-2:]
        return 60 * int(m) + int(s)

    def segments(raw):
        txt = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", (raw or "").strip())
        try:
            d = json.loads(txt)
            segs = d.get("segments", []) if isinstance(d, dict) else []
        except Exception:
            segs = []
            for m in re.finditer(r"\{[^{}]*\}", txt):
                try:
                    segs.append(json.loads(m.group(0)))
                except Exception:
                    pass
        return [(mmss(s["start"]), mmss(s["end"])) for s in segs if isinstance(s, dict) and "start" in s and "end" in s]

    def full_budget(r):
        n = len(r["subset"])
        return n if (r["kind"] == "random" and n in (1, 2, 4, 8, 16)) or (r["kind"] == "keepall" and n == 60) else None

    rows, curves = [], {}
    for s, data in (("Casc. Gemma", [json.loads(l) for l in gem.open()]),
                    ("E2E Qwen", [r for f in qwn for r in map(json.loads, f.open())])):
        by_b = {}
        for r in data:
            b = full_budget(r)
            if b:
                by_b.setdefault(b, []).append(r)
        for b in sorted(by_b):
            rs = by_b[b]
            tk = np.array([n_tokens(r["raw_text"]) for r in rs])
            segs = [segments(r["raw_text"]) for r in rs]
            dur = np.concatenate([[e - st for st, e in sg] for sg in segs if sg])
            rows.append({"system": PAPER_NAME[s], "B": "no-skim" if b == 60 else b, "skimmed (s)": 10 * b, "n": len(rs),
                         "tokens p50": int(np.median(tk)), "tokens p90": int(np.percentile(tk, 90)),
                         "segments p50": int(np.median([len(sg) for sg in segs])),
                         "segment length p50 (s)": float(np.median(dur)),
                         f"cut off at {cap} (%)": round(100 * np.mean([r["finish_reason"] == "length" for r in rs]), 1)})
            curves.setdefault(s, []).append({"skimmed_s": 10 * b, "tokens_p10": float(np.percentile(tk, 10)),
                                             "tokens_p50": float(np.median(tk)), "tokens_p90": float(np.percentile(tk, 90)),
                                             "segment_length_p50": float(np.median(dur))})
    return {"cap": cap, "tokenizer": tokenizer, "table": rows, "curves": curves}


# ---------------------------------------------------------------- boundary detectors (bF1)

TOL = 150.0
EMB_ROOT = LB1 / "msclap_embeddings_manifest"
PROBE = LB1 / "msclap_probe/scores/linear-pair"


def _unit(e):
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def cos_novelty(emb, k):
    """score for the boundary before clip j (j >= 1): mean cosine distance of clip j to the previous k clips."""
    u = _unit(emb)
    n = len(u)
    s, c = np.zeros(n), np.zeros(n)
    for i in range(1, k + 1):
        s[i:] += 1.0 - np.einsum("ij,ij->i", u[i:], u[:-i])
        c[i:] += 1
    return s[1:] / c[1:]


def probe_scores_from_emb(emb):
    """Ego4D-trained linear-pair probe: logistic regression on [a, b, |a-b|, a*b] of L2-normalised neighbours."""
    w = np.load(PROBE / "model_weights.npz")
    wt, b = w["weight"].ravel(), float(w["bias"].ravel()[0])
    u = _unit(emb).astype(np.float32)
    a, c = u[:-1], u[1:]
    x = np.concatenate([a, c, np.abs(a - c), a * c], 1)
    return 1 / (1 + np.exp(-(x @ wt + b)))


def gt_bounds(actions, end):
    from long_audio.eval.metrics import _boundary_times
    ev = []
    for a in sorted(actions, key=lambda a: float(a["start"])):
        lab = a.get("event") or a.get("label")
        if ev and ev[-1]["label"] == lab:
            ev[-1]["end"] = float(a["end"])
        else:
            ev.append({"label": lab, "start": float(a["start"]), "end": float(a["end"])})
    return np.array(_boundary_times(ev, duration_s=end))


def bf1(pred, gt):
    """Boundary F1 with tolerance TOL (same definition as metrics.boundary_f1, vectorised)."""
    pred, gt = np.sort(np.asarray(pred, float)), np.sort(np.asarray(gt, float))
    if len(pred) == 0 or len(gt) == 0:
        return 0.0

    def hit(x, ref):
        if len(ref) == 1:
            return np.abs(x - ref[0]) <= TOL
        i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
        return np.minimum(np.abs(x - ref[i - 1]), np.abs(x - ref[i])) <= TOL
    p, r = hit(pred, gt).mean(), hit(gt, pred).mean()
    return 2 * p * r / (p + r) if p + r else 0.0


def det_points(ds):
    """[(candidate times, {detector: scores}, [(gt boundaries, end), ...])] per recording."""
    if ds == "sins":
        d = np.load(RUNS / "msclap_embeddings/sins_7s.npz")
        emb, start = d["embeddings"], d["start_s"]
        acts = json.loads((REPO_ROOT / "datasets/SINS/manifest.json").read_text())["annotations"]
        end = max(float(a["end"]) for a in acts)
        sc = {"cosine K=1": cos_novelty(emb, 1), "cosine K=45": cos_novelty(emb, 45), "learned boundary": probe_scores_from_emb(emb)}
        return [(start[1:], sc, [(gt_bounds(acts, end), end)])]
    key = {"ego4d": "ego4d_test", "egolife": "egolife"}[ds]
    probe = {r["uid"]: np.array(r["score"]) for r in map(json.loads, (PROBE / f"{key}.jsonl").open())}
    man = {v["uid"]: v for v in json.loads(RAW_MAN[ds].read_text())["videos"]}
    out = []
    for uid in sorted(keepall_uids(ds)):
        f = EMB_ROOT / ds / "embeddings" / f"{uid}.npy"
        if not f.exists() or uid not in probe:
            continue
        emb = np.load(f)
        t = 7.0 * np.arange(1, len(emb))
        sc = {"cosine K=1": cos_novelty(emb, 1), "cosine K=45": cos_novelty(emb, 45), "learned boundary": probe[uid][:len(t)]}
        gts = []
        for p in man[uid]["passes"].values():
            if p.get("actions"):
                end = max(float(a["end"]) for a in p["actions"])
                gts.append((gt_bounds(p["actions"], end), end))
        out.append((t, sc, gts))
    return out


def det_bf1() -> dict:
    fracs = np.geomspace(1e-3, 0.6, 50)  # fraction of candidates flagged (threshold sweep)
    density = [1, 2, 4, 8]  # boundaries per 600 s
    best_rows, dens_rows = [], []
    dets = ("cosine K=1", "cosine K=45", "learned boundary")
    for ds, dl in [("sins", "SINS"), ("ego4d", "Ego4D"), ("egolife", "EgoLife")]:
        pts = det_points(ds)
        # best global threshold (degenerates on Ego4D / EgoLife: dense boundaries always hit the ~5-min grid)
        for det in dets:
            pooled = np.concatenate([sc[det] for _, sc, _ in pts])
            best = (-1, None, None)
            for fr in fracs:
                thr = np.quantile(pooled, 1 - fr)
                f1s, ev = [], []
                for t, sc, gts in pts:
                    pred = t[:len(sc[det])][sc[det] > thr]
                    for g, end in gts:
                        pr = pred[pred < end]
                        f1s.append(bf1(pr, g))
                        ev.append(bf1(end * np.arange(1, len(pr) + 1) / (len(pr) + 1), g))
                if np.mean(f1s) > best[0]:
                    best = (float(np.mean(f1s)), float(np.mean(ev)), float(fr))
            best_rows.append({"dataset": dl, "detector": det, "bF1": best[0], "evenly spaced (same count)": best[1],
                              "flagged fraction": best[2], "recordings": len(pts)})
        # matched density: exactly round(d * T / 600) boundaries in every recording (and annotation pass) of length T
        ev_row = {"dataset": dl, "detector": "evenly spaced"}
        for d in density:
            ev_row[f"{d}/10 min"] = float(np.mean([bf1(end * np.arange(1, k + 1) / (k + 1), g) for t, sc, gts in pts
                                                   for g, end in gts for k in [max(1, int(round(d * end / 600)))]]))
        for det in dets:
            row = {"dataset": dl, "detector": det}
            for d in density:
                f1s = []
                for t, sc, gts in pts:
                    cand, s = t[:len(sc[det])], sc[det]
                    for g, end in gts:
                        k = max(1, int(round(d * end / 600)))
                        m = cand < end
                        f1s.append(bf1(cand[m][np.argsort(-s[m], kind="stable")[:k]], g))
                row[f"{d}/10 min"] = float(np.mean(f1s))
            dens_rows.append(row)
        dens_rows.append(ev_row)
    return {"tolerance_s": TOL, "density": density, "best_threshold": best_rows, "matched_density": dens_rows}


# ---------------------------------------------------------------- training configs

def training() -> dict:
    hp = []
    for s, reg_root, rl_root in (("Casc. Gemma", RUNS / "selection-v2/models", P / "rl/gemma"),
                                 ("E2E Qwen", RUNS / "selection-v2-e2e-qwen/models", P / "rl_v2/qwen")):
        for sel in ("text", "audio-bi", "audio-none"):
            for stage, f in (("regression", reg_root / f"{sel}_mix" / "metrics.json"), ("RL", rl_root / f"{sel}_mix" / "metrics.json")):
                if not f.exists():
                    continue
                m = json.loads(f.read_text())
                c = m.get("config", {})
                keys = (("epochs", "patience", "batch_windows", "lr_encoder", "lr_head") if stage == "regression" else
                        ("steps", "windows_per_step", "k", "lr_encoder", "lr_head", "kl_beta", "target_topb_mass", "eval_every",
                         "val_check_windows", "budgets"))
                hp.append({"system": PAPER_NAME[s], "skim model": SEL_NAME[sel], "stage": stage,
                           "lambda": m.get("lam"), "tau": m.get("tau"), **{k: c.get(k) for k in keys}})
    abl = []
    dirs = {("Casc. Gemma 4", "default"): RUNS / "selection-v2/models/audio-bi_mix",
            ("E2E Qwen 3-o", "default"): RUNS / "selection-v2-e2e-qwen/models/audio-bi_mix"}
    for s, k in (("Casc. Gemma 4", "gemma"), ("E2E Qwen 3-o", "qwen")):
        dirs[(s, "w/o length weighting")] = P / "ablation" / k / "audio-bi_mix_nolen"
        dirs[(s, "plain MSE")] = P / "ablation" / k / "audio-bi_mix_plainmse"
    for (s, v), d in dirs.items():
        m = json.loads((d / "metrics.json").read_text())
        abl.append({"system": s, "variant": v, "best_epoch": m["best_epoch"], "val_spearman": m["best_val_spearman"]})
    return {"hyperparameters": hp, "regression_ablation": abl}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--only", nargs="*", default=None,
                   help="Subset of: results raw_metrics copy human_ref data_stats qwen_length det_bf1 training")
    args = p.parse_args()
    want = set(args.only) if args.only else {"results", "raw_metrics", "copy", "human_ref", "data_stats", "qwen_length",
                                             "det_bf1", "training"}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((P / "results.json").read_text())
    if "results" in want:
        dump("results.json", rows)
    if "raw_metrics" in want:
        df = raw_metrics(rows)
        df.to_csv(OUT / "raw_metrics.csv", index=False)
        print(f"wrote paper/data/raw_metrics.csv ({len(df)} rows)", flush=True)
    if "copy" in want:
        for f in COPY:
            dump(f, json.loads((P / f).read_text()))
    for name, fn in (("human_ref", human_ref), ("data_stats", data_stats), ("qwen_length", qwen_length),
                     ("det_bf1", det_bf1), ("training", training)):
        if name in want:
            dump(f"{name}.json", fn())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
