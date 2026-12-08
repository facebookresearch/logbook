# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Reproduce one paper data point (a skim cell on one dataset) with a single command.

    python scripts/paper/repro.py <cell> <dataset>              # print the commands
    python scripts/paper/repro.py <cell> <dataset> --run seg     # run a step here (seg | desc | generate | all)

<cell> is the cell directory name, e.g. cascB_gemma4-31b_selfill-uniform-b4, e2e_qwen3-omni_selfill-audio-bi_mix_rl-b8,
cascB_luna_selfill-xfer-gemma-text_mix-b2, e2e_gemini_selfill-cos-r40; <dataset> is ego4d or egolife. Every row of
runs/paper-v1/results.json carries its cell / dataset (and these commands, under "repro").

Steps (all commands run from the repo root; paths are relative to it):
  upstream   how the selector scores the policy reads were produced (train_scorer.py / train_rl.py, rebuilt from the
             config stored in the model's metrics.json; calibrate_skim7.py for cosine / probe). Informational.
  generate   run_selection_cells.py for exactly this policy (and budget) -> <out-root>/<cell>/... . Where it runs:
             Gemma / Qwen on a 4-GPU node; Gemini (GOOGLE_API_KEY) / GPT 5.6 (OPENAI_API_KEY, OPENAI_BASE_URL) via API.
             Random policies are generated on both datasets' windows so the seeded draws match the paper's cells.
  seg        scripts/eval_segmentation.py on the cell (CPU, any host).
  desc       description eval (OLMo facts + BART-MNLI; scripts/eval_descriptions.py, one GPU).
  collect    scripts/paper/collect.py -> runs/paper-v1/results.json, scripts/paper/export_paper_data.py -> paper/data/,
             then notebooks/skimming_summary.ipynb.

--out-root defaults to the paper's own run root for that cell (so `seg` / `desc` re-score the stored cell); give a
fresh root (e.g. runs/repro/cells) together with `--run generate` to regenerate the cell from scratch.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = REPO_ROOT / "runs"
W = RUNS / "selection-v1/windows"
WINDOWS = {"ego4d": W / "ego4d_test.jsonl", "egolife": W / "egolife.jsonl"}
STAGE_A_7S = RUNS / "logbook-v1-20261019T212519Z/stageA_7s/cascA_af3-hf"
GEMINI_ID = "gemini-3.5-flash"
ROOTS = [RUNS / "paper-v1/cells", RUNS / "selection-v2/cells", RUNS / "selection-v2-e2e-qwen/cells",
         RUNS / "selection-v1/cells"]

SYSTEMS = {  # prefix -> (arch, model, host)
    "cascB_gemma4-31b": ("cascade", "gemma4-31b", "gpu4"),
    "e2e_qwen3-omni": ("e2e", "qwen3-omni", "gpu4"),
    "cascB_gemini": ("cascade", "gemini", "api"),
    "cascB_luna": ("cascade", "luna", "api"),
    "e2e_gemini": ("e2e", "gemini", "api"),
}
PAT = re.compile(r"^(cascB_gemma4-31b|e2e_qwen3-omni|cascB_gemini|cascB_luna|e2e_gemini)_selfill-(.+?)(?:-b(\d+))?$")


def parse_cell(cell: str):
    m = PAT.match(cell)
    if not m:
        raise SystemExit(f"not a paper skim cell: {cell}")
    prefix, pol, b = m.group(1), m.group(2), m.group(3)
    return prefix, pol, int(b) if b else None


def find_root(cell: str) -> Path:
    for r in ROOTS:
        if (r / cell).is_dir():
            return r
    raise SystemExit(f"{cell} not found under {[str(r) for r in ROOTS]}")


def cell_dataset_dir(root: Path, cell: str, prefix: str, pol: str, ds: str) -> Path:
    if prefix.startswith("e2e"):
        return root / cell / ds
    stage = "cascA_af3-hf-7s" if re.match(r"^(cos|probe)-r\d+$", pol) else "cascA_af3-hf"
    return root / cell / stage / ds


def desc_name(root: Path, cell: str, prefix: str, pol: str, ds: str) -> str:
    rel = cell_dataset_dir(root, cell, prefix, pol, ds).relative_to(root)
    return "__".join(rel.parts[:-1])


def scores_path(prefix: str, pol: str) -> Path | None:
    """Selector scores the policy reads (None for score-free policies)."""
    qwen = prefix.startswith("e2e_qwen")
    if pol == "msclapnov":
        return RUNS / "selection-v1/msclap_novelty/scores.jsonl"
    m = re.match(r"^xfer-(gemma|qwen)-(.+_mix)_rl$", pol)  # transferred RL skim models (Gemma: rl, Qwen: rl_v2 step 140)
    if m:
        return RUNS / ("paper-v1/rl/gemma" if m.group(1) == "gemma" else "paper-v1/rl_v2/qwen") / m.group(2) / "scores.jsonl"
    m = re.match(r"^xfer-(gemma|qwen)-(.+)$", pol)
    if m:
        return RUNS / ("selection-v2" if m.group(1) == "gemma" else "selection-v2-e2e-qwen") / "models" / m.group(2) / "scores.jsonl"
    m = re.match(r"^(.+_mix_(?:nolen|plainmse))$", pol)  # regression ablations: no length weighting / plain MSE
    if m:
        return RUNS / "paper-v1/ablation" / ("qwen" if qwen else "gemma") / m.group(1) / "scores.jsonl"
    m = re.match(r"^(.+_mix)_rl$", pol)
    if m:
        return RUNS / ("paper-v1/rl_v2/qwen" if qwen else "paper-v1/rl/gemma") / m.group(1) / "scores.jsonl"
    if re.match(r"^(text|audio-bi|audio-none)_(mix|facc|desc)$", pol):
        return RUNS / ("selection-v2-e2e-qwen" if qwen else "selection-v2") / "models" / pol / "scores.jsonl"
    return None


def config_command(script: str, metrics: Path) -> str:
    """Rebuild a training command from the config stored in metrics.json."""
    cfg = json.loads(metrics.read_text())["config"]
    args = []
    for k, v in cfg.items():
        if v in ("None", "False", None):
            continue
        flag = "--" + k.replace("_", "-")
        if v == "True":
            args.append(flag)
        elif v.startswith("[") and "PosixPath" in v:
            args += [flag] + re.findall(r"PosixPath\('([^']+)'\)", v)
        elif v.startswith("["):
            args += [flag] + re.findall(r"[-\w./:]+", v)
        else:
            args += [flag, v]
    return f"envs/las-all/bin/python {script} " + " ".join(shlex.quote(a) for a in args)


def upstream(prefix: str, pol: str) -> list[str]:
    out = []
    sp = scores_path(prefix, pol)
    if sp is not None and (sp.parent / "metrics.json").exists():
        script = "scripts/selection/train_rl.py" if "/rl" in str(sp) else "scripts/selection/train_scorer.py"
        out.append(f"# selector -> {sp}  (1-4 GPUs)\n" + config_command(script, sp.parent / "metrics.json"))
    m = re.match(r"^(cos|probe)-r(\d+)$", pol)
    if m:
        k = m.group(1)
        val = (RUNS / "logbook-v1-20261019T212519Z/msclap_embeddings_manifest_val/ego4d/scores.jsonl" if k == "cos"
               else RUNS / "paper-v1/probe/linear-clip/ego4d_val.jsonl")
        ev = ([RUNS / f"logbook-v1-20261019T212519Z/msclap_embeddings_manifest/{d}/scores.jsonl" for d in ("ego4d", "egolife")]
              if k == "cos" else [RUNS / "paper-v1/probe/linear-clip/ego4d_test.jsonl", RUNS / "paper-v1/probe/linear-clip/egolife.jsonl"])
        if k == "probe":
            out.append("# linear-clip probe (CPU)\nenvs/bin/python scripts/probe_msclap_boundaries.py "
                       f"--emb-root {RUNS}/logbook-v1-20261019T212519Z/msclap_embeddings_manifest "
                       f"--train-root {RUNS}/logbook-v1-20261019T212519Z/msclap_embeddings_manifest_train "
                       f"--val-root {RUNS}/logbook-v1-20261019T212519Z/msclap_embeddings_manifest_val "
                       f"--probes linear-clip --norm l2 --device cpu --save-scores {RUNS}/paper-v1/probe "
                       f"--out {RUNS}/paper-v1/probe/results.json")
        out.append(f"# thresholds calibrated on Ego4D val -> {RUNS}/paper-v1/skim7/{k}/r*.json (CPU)\n"
                   f"envs/bin/python scripts/selection/calibrate_skim7.py --val-scores {val} --scores {' '.join(map(str, ev))} "
                   f"--val-windows {W}/ego4d_val.jsonl --windows {WINDOWS['ego4d']} {WINDOWS['egolife']} "
                   f"--rates 10 20 40 80 --out {RUNS}/paper-v1/skim7/{k}")
    return out


def generate(prefix: str, pol: str, b: int | None, ds: str, out_root: Path) -> str:
    arch, model, host = SYSTEMS[prefix]
    windows = [WINDOWS["ego4d"], WINDOWS["egolife"]] if pol == "random" else [WINDOWS[ds]]
    sp = scores_path(prefix, pol)
    m = re.match(r"^(cos|probe)-r(\d+)$", pol)
    if sp is not None:
        spec = f"scores:{pol}={sp}"
    elif m:
        spec = f"skim7:{pol}={RUNS}/paper-v1/skim7/{m.group(1)}/r{m.group(2)}.json"
    else:
        spec = pol
    a = ["--mode fill", f"--windows {' '.join(map(str, windows))}", f"--policies {spec}", f"--run-root {out_root}",
         "--max-new-tokens 4096"]
    if b is not None:
        a.append(f"--budgets {b}")
    if arch == "cascade" and m:
        a.append(f"--stage-a-7s ego4d={STAGE_A_7S}/ego4d egolife={STAGE_A_7S}/egolife --chunk-clips7 85")
    tag = re.sub(r"[^\w.-]", "_", f"{prefix}-{pol}-b{b}")
    if model == "qwen3-omni":
        common = ("scripts/selection/run_selection_cells.py --arch e2e --model qwen3-omni --chunk-captions 8 --chunk-clips7 11 "
                  + " ".join(a) + f" --answers-dir {out_root}/_answers_repro_{tag}")
        return ("# 4-GPU node (two TP=2 shards), then collect\n"
                f"for i in 0 1; do CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) envs/las-all/bin/python {common} "
                "--shard $i --n-shards 2 --tp 2 --gpu-mem 0.90 --max-num-seqs 64 --chunk-size 2000 & done; wait; "
                f"envs/las-all/bin/python {common} --collect")
    if model == "gemma4-31b":
        return ("# 4-GPU node (Gemma4-31B TP=4)\n"
                "envs/las-all/bin/python scripts/selection/run_selection_cells.py " + " ".join(a))
    mid = "" if model == "luna" else f" --model-id {GEMINI_ID}"
    archf = " --arch e2e" if arch == "e2e" else ""
    keys = "OPENAI_API_KEY / OPENAI_BASE_URL" if model == "luna" else "GOOGLE_API_KEY"
    return (f"# API ({keys} set in the environment)\n"
            f"envs/bin/python scripts/selection/run_selection_cells.py --backend api{archf} --model {model}{mid} "
            + " ".join(a) + f" --workers 6 --answers-dir {out_root}/_answers_repro_{tag}")


def _rel(x):
    """Paths in a command (str or list of str) relative to the repo root (commands run from the repo root)."""
    if isinstance(x, list):
        return [_rel(v) for v in x]
    return x.replace(f"{REPO_ROOT}/", "")


def commands(cell: str, ds: str, out_root: Path | None = None) -> dict:
    """The commands that reproduce one data point, with paths relative to the repo root."""
    return {k: _rel(v) for k, v in _commands(cell, ds, out_root).items()}


def _commands(cell: str, ds: str, out_root: Path | None = None) -> dict:
    prefix, pol, b = parse_cell(cell)
    root = out_root or find_root(cell)
    d = cell_dataset_dir(root, cell, prefix, pol, ds)
    name = desc_name(root, cell, prefix, pol, ds)
    return {
        "upstream": upstream(prefix, pol),
        "generate": generate(prefix, pol, b, ds, root),
        "seg": f"envs/bin/python scripts/eval_segmentation.py --version v2 --dataset {ds} {d}",
        "desc": ("# 1 GPU; outputs to <root>/eval_descriptions/<dataset>/<name>\n"
                 f"echo '[{{\"name\": \"{name}\", \"path_template\": \"{d}/{{uid}}\"}}]' > /tmp/cells_{name}.json && "
                 f"envs/bin/python scripts/eval_descriptions.py eval --version v2 --dataset {ds} --cells-config /tmp/cells_{name}.json "
                 f"--afg-tp 1 --output-root {root}/eval_descriptions/{ds}/{name}"),
        "collect": ("envs/bin/python scripts/paper/collect.py && envs/bin/python scripts/paper/export_paper_data.py"
                    "   # then re-run notebooks/skimming_summary.ipynb"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n\n", 1)[1])
    p.add_argument("cell")
    p.add_argument("dataset", choices=["ego4d", "egolife"])
    p.add_argument("--run", choices=["seg", "desc", "generate", "all"], default=None)
    p.add_argument("--out-root", type=Path, default=None)
    args = p.parse_args()
    if args.run in ("generate", "all") and (args.out_root is None or args.out_root.resolve() in [r.resolve() for r in ROOTS]):
        raise SystemExit("--run generate writes a new cell: give a fresh --out-root (e.g. runs/repro/cells); "
                         "the paper's run roots are never overwritten")
    c = commands(args.cell, args.dataset, args.out_root)
    if args.run is None:
        for step in ("upstream", "generate", "seg", "desc", "collect"):
            v = c[step]
            print(f"## {step}")
            for line in (v if isinstance(v, list) else [v]):
                print(line)
            print()
        return 0
    steps = ["generate", "seg", "desc"] if args.run == "all" else [args.run]
    for step in steps:
        cmd = c[step].split("\n", 1)[-1]
        print(f"## {step}: {cmd}", flush=True)
        r = subprocess.run(cmd, shell=True, cwd=REPO_ROOT)
        if r.returncode:
            return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
