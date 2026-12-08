# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""PFLOPs per 24 h of audio for every skim cell of the open systems (Fig 7), split by component.

Per-unit costs come from the previous paper's measurements (scripts/compute_flops_desc_v4.py, written to
notebooks/data/flops_desc_v4_24h_{nonclap,clap}.json): measured prefill FLOPs of AF3 per 10-s sub-chunk and
of Qwen3-Omni per 10-min chunk, active parameter counts, and the MSCLAP encoder forward. Token counts are
the real prompts / answers of each cell (model tokenizers; --approx-tokens uses chars / 4).

Components:
  selector  MSCLAP-10s on every 10-s chunk (audio-bi / audio-none), MSCLAP on every 7-s clip (cosine,
            probe), ModernBERT-large on every caption (text); 0 for uniform / random / oracle / keep-all;
  stage_a   AF3 captioning (cascade only) of the kept clips, or of all audio for the text selector;
  llm       Gemma4-31B prompt + completion tokens (2 N per token), or Qwen3-Omni prefill (scaled by the
            prompt's audio seconds) + 2 N per completion token.
Approximations (stated in the paper): AF3 / MSCLAP cost scales with clip length (7-s vs 10-s); MSCLAP-10s
(STFT hop 441) costs 1000/1378 of the measured hop-320 10-s forward.

Usage (needs the tokenizers; run where the HF cache is):
    python scripts/paper/cost_24h.py --cells runs/paper-v1/cells runs/selection-v2/cells ... \\
        --out runs/paper-v1/cost_24h.json
    # add the minute-level no-skim baselines (Logbook-v1 run) to an existing file:
    python scripts/paper/cost_24h.py --update --minute-root runs/logbook-v1-20261019T212519Z --out runs/paper-v1/cost_24h.json \\
        [--minute-cascade-chars-per-token 3.36,3.16]   # only where the Gemma 4 tokenizer is not cached
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

FLOPS = REPO_ROOT / "notebooks/data"
DAY_S = 86400.0


def unit_costs() -> dict:
    nc = json.loads((FLOPS / "flops_desc_v4_24h_nonclap.json").read_text())
    cl = json.loads((FLOPS / "flops_desc_v4_24h_clap.json").read_text())
    gemma = next(v for v in nc["text_llm"] if v["model"] == "gemma4-31b")
    qwen = next(v for v in nc["e2e"] if v["model"] == "qwen3-omni")
    af3 = next(v for v in nc["cap"] if v["model"] == "af3-hf")
    msclap = next(v for v in cl["clap"] if v["model"] == "msclap-cap")
    q_text_prompt = qwen["text_prompt_toks_24h"] / 144  # tokens of the text part of a 10-min prompt
    q_audio_prefill_per_s = (qwen["prefill_flops_per_chunk"] - 2e9 * qwen["n_active_B"] * q_text_prompt) / 600.0
    return {
        "gemma_2n": 2e9 * gemma["n_active_B"],
        "qwen_2n": 2e9 * qwen["n_active_B"],
        "qwen_audio_prefill_per_s": q_audio_prefill_per_s,
        "af3_per_10s": af3["prefill_flops_per_sub_chunk"] + 2e9 * af3["n_active_B"] * af3["completion_toks_24h"] / 8640,
        "msclap_per_10s": msclap["flops_per_encoder_forward"],  # hop 320, 10 s
        "msclap10_per_10s": msclap["flops_per_encoder_forward"] * 1000 / 1378,  # hop 441
        "modernbert_2n": 2 * 0.395e9,
    }


def selector_kind(policy: str) -> str:
    if policy.startswith(("cos-", "msclapnov")):
        return "msclap7"
    if policy.startswith("probe-"):
        return "msclap7"
    if policy.startswith(("audio-bi", "audio-none", "audio-causal")):
        return "msclap10"
    if policy.startswith("text"):
        return "text"
    return "none"  # uniform, random, keepall, oracle-n*


def cell_cost(cell: Path, arch: str, policy: str, tok, u: dict, tok_completion=None) -> dict:
    """Total FLOPs by component over the cell's recordings, plus the recordings' total duration."""
    dur = 0.0
    sel = stage_a = llm = 0.0
    n_prompt_tok = n_comp_tok = 0
    for summ in sorted(cell.glob("*/summary.json")):
        s = json.loads(summ.read_text())
        d = float(s["audio_duration_s"])
        dur += d
        kind = selector_kind(policy)
        if kind == "msclap10":
            sel += u["msclap10_per_10s"] * d / 10.0
        elif kind == "msclap7":
            sel += u["msclap_per_10s"] * d / 10.0
        elif kind == "text":
            sel += u["af3_per_10s"] * d / 10.0  # captions of all audio are the text selector's input
            sel += u["modernbert_2n"] * 40 * d / 10.0
        for cf in s["chunk_files"]:
            rec = json.loads(Path(summ.parent / Path(cf).name).read_text())
            pt, ct = tok(rec.get("prompt") or ""), (tok_completion or tok)(rec.get("raw_text") or "")
            n_prompt_tok += pt
            n_comp_tok += ct
            llm += (u["gemma_2n"] if arch == "cascade" else u["qwen_2n"]) * (pt + ct)
        keep = s.get("config", {}).get("keep_fraction")
        kept_s = (keep if keep is not None else 1.0) * d
        if arch == "cascade" and kind != "text":
            stage_a += u["af3_per_10s"] * kept_s / 10.0
        if arch == "e2e":
            llm += u["qwen_audio_prefill_per_s"] * kept_s
    return {"duration_s": dur, "selector": sel, "stage_a": stage_a, "llm": llm,
            "prompt_tokens": n_prompt_tok, "completion_tokens": n_comp_tok}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cells", type=Path, nargs="*", default=[], help="Run roots holding selfill cells.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--approx-tokens", action="store_true")
    p.add_argument("--minute-root", type=Path, default=None,
                   help="Logbook-v1 run root (minute-level output, 10-min chunks, no skimming): adds its Gemma 4 / Qwen 3-o "
                        "cells as '<prefix>_minute-keepall/<dataset>'.")
    p.add_argument("--update", action="store_true", help="Load --out and add / overwrite only the cells computed now.")
    p.add_argument("--minute-cascade-chars-per-token", type=str, default=None,
                   help="PROMPT,COMPLETION chars per Gemma token for the --minute-root cascade cells, for hosts without the "
                        "Gemma 4 tokenizer (measured on the second-level no-skim cell vs its tokenizer counts: 3.36,3.16).")
    args = p.parse_args()
    u = unit_costs()
    toks = {}
    if args.approx_tokens:
        toks = defaultdict(lambda: (lambda s: len(s) // 4))
    else:
        from transformers import AutoTokenizer
        for key, mid in (("cascade", "google/gemma-4-31B-it"), ("e2e", "Qwen/Qwen3-Omni-30B-A3B-Instruct")):
            t = AutoTokenizer.from_pretrained(mid)
            toks[key] = (lambda t: (lambda s: len(t(s, add_special_tokens=False)["input_ids"])))(t)
    out = json.loads(args.out.read_text()) if args.update and args.out.exists() else {"units": u, "cells": {}}
    out["units"] = u
    pat = re.compile(r"^(cascB_gemma4-31b|e2e_qwen3-omni)_selfill-(.+)$")
    for root in args.cells:
        for c in sorted(root.iterdir()):
            m = pat.match(c.name)
            if not m:
                continue
            arch = "cascade" if m.group(1).startswith("cascB") else "e2e"
            ds_dirs = [x for x in (c / "ego4d", c / "egolife") if x.is_dir()] or \
                      [x for x in sorted(c.glob("*/*")) if x.name in ("ego4d", "egolife")]
            for ds_dir in ds_dirs:
                r = cell_cost(ds_dir, arch, m.group(2), toks[arch], u)
                if not r["duration_s"]:
                    continue
                per_day = {k: r[k] * DAY_S / r["duration_s"] / 1e15 for k in ("selector", "stage_a", "llm")}
                out["cells"][f"{c.name}/{ds_dir.name}"] = {**r, "pflops_24h": {**per_day, "total": sum(per_day.values())}}
                print(f"{c.name:60s} {ds_dir.name:8s} " + " ".join(f"{k}={v:.2f}" for k, v in per_day.items())
                      + f" total={sum(per_day.values()):.2f} PF/24h", flush=True)
    if args.minute_root:
        for prefix, arch in (("cascB_gemma4-31b", "cascade"), ("e2e_qwen3-omni", "e2e")):
            for ds in ("ego4d", "egolife"):
                ds_dir = args.minute_root / prefix / ("cascA_af3-hf" if arch == "cascade" else "") / ds
                if not ds_dir.is_dir():
                    continue
                tok, tok_c = toks[arch], None
                if arch == "cascade" and args.minute_cascade_chars_per_token:
                    cp, cc = map(float, args.minute_cascade_chars_per_token.split(","))
                    tok, tok_c = (lambda s, cp=cp: round(len(s) / cp)), (lambda s, cc=cc: round(len(s) / cc))
                r = cell_cost(ds_dir, arch, "keepall", tok, u, tok_c)
                if not r["duration_s"]:
                    continue
                per_day = {k: r[k] * DAY_S / r["duration_s"] / 1e15 for k in ("selector", "stage_a", "llm")}
                key = f"{prefix}_minute-keepall/{ds}"
                out["cells"][key] = {**r, "pflops_24h": {**per_day, "total": sum(per_day.values())}}
                print(f"{key:60s} " + " ".join(f"{k}={v:.2f}" for k, v in per_day.items())
                      + f" total={sum(per_day.values()):.2f} PF/24h", flush=True)
    args.out.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
