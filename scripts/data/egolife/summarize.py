# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Stage 5 of the EgoLife data-prep pipeline: OLMo-based prose summarization.

Reads Stage 4's ``activity_labels.json``, runs OLMo on every window's cleaned
text with the prompt at ``summarize_prompt.txt`` (same directory, user-
editable), and writes ``summarized_labels.json`` with a new ``summary`` field
per window.

Stage 6 (``build_manifest.py``) reads this file and surfaces the ``summary``
field in the final manifest.

Input shape:
    {
      "sessions": {
        "<uid>": {
          "windows": [{"start": float, "end": float, "cleaned_text": str, ...}, ...],
          "actions": [...], "error": null|str,
        }, ...
      }, ...
    }

Output shape: same as input, with each window gaining a ``summary`` field
(string, 2-3 sentences). Sessions with ``error != null`` are copied through
unchanged.

Usage:
    summarize.py --input activity_labels.json --output summarized_labels.json \
                 --prompt scripts/data/egolife/summarize_prompt.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_MODEL = "allenai/Olmo-3-7B-Instruct"
DEFAULT_PROMPT = Path(__file__).parent / "summarize_prompt.txt"
DEFAULT_FIELD_IN = "cleaned_text"
DEFAULT_FIELD_OUT = "summary"


def _summary_messages(system_prompt: str, text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Input: {text}\nOutput:"},
    ]


def _parse_summary(raw: str, fallback: str) -> str:
    """Strip common wrappers from the model reply, fall back to input on empty."""
    stripped = raw.strip().strip("`\"' ")
    for prefix in ("Output:", "Summary:", "Rewritten:"):
        if stripped.lower().startswith(prefix.lower()):
            stripped = stripped[len(prefix):].strip()
    return stripped or fallback


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True, type=Path,
                   help="Stage-4 activity_labels.json")
    p.add_argument("--output", required=True, type=Path,
                   help="Where to write summarized_labels.json")
    p.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT,
                   help=f"Prompt file (default: {DEFAULT_PROMPT})")
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--field-in", default=DEFAULT_FIELD_IN,
                   help="Per-window source text field (default: cleaned_text)")
    p.add_argument("--field-out", default=DEFAULT_FIELD_OUT,
                   help="Per-window destination summary field (default: summary)")
    p.add_argument("--max-tokens", type=int, default=220)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    args = p.parse_args()

    system_prompt = args.prompt.read_text().strip()
    if not system_prompt:
        print(f"[summarize] FATAL: prompt file {args.prompt} is empty", file=sys.stderr)
        return 1

    stage4 = json.loads(args.input.read_text())
    sessions = stage4.get("sessions", {})

    # Flatten: (uid, window_idx) -> text. Preserve order so we can reattach.
    index: list[tuple[str, int]] = []
    texts: list[str] = []
    for uid, sess in sessions.items():
        if sess.get("error"):
            continue
        for i, w in enumerate(sess.get("windows", [])):
            text = w.get(args.field_in)
            if not text:
                continue
            index.append((uid, i))
            texts.append(text)

    print(f"[summarize] {len(texts)} windows across {len(sessions)} sessions "
          f"(prompt={args.prompt.name}, model={args.model_id})", flush=True)
    if not texts:
        print("[summarize] nothing to do; writing input through unchanged",
              flush=True)
        args.output.write_text(json.dumps(stage4, indent=2))
        return 0

    print(f"[summarize] loading vLLM", flush=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_id)
    llm = LLM(
        model=args.model_id,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=8192,
    )
    sp = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=["\nInput:", "\n\n"],
    )

    chat_prompts = [
        tok.apply_chat_template(
            _summary_messages(system_prompt, t),
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in texts
    ]
    print(f"[summarize] generating {len(chat_prompts)} completions", flush=True)
    outs = llm.generate(chat_prompts, sp)

    # Reattach to windows.
    for (uid, wi), text, out in zip(index, texts, outs):
        raw = out.outputs[0].text
        sessions[uid]["windows"][wi][args.field_out] = _parse_summary(raw, fallback="")
        sessions[uid]["windows"][wi][f"raw_{args.field_out}"] = raw

    stage4["summarize_date"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stage4["summarize_model_id"] = args.model_id
    stage4["summarize_prompt_path"] = str(args.prompt)
    stage4["summarize_field_out"] = args.field_out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stage4, indent=2))
    print(f"[summarize] wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
