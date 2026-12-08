# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""RL (RLOO) fine-tuning of a v2 caption-selection scorer, in the same setting as its regression data.

Same windows (Ego4D train), budgets (B in {1,2,4,8}, scaled for tail windows), prompts and reward as the v2
rollouts: per-window skim prompt with descriptions at temperature 0, reward fAcc + lambda * description F1
(lambda from the regressor's metrics.json), 12 subsets per (window, budget). Systems (--arch):
  cascade  Gemma4-31B on the subset's 10-s AF3 captions (vLLM TP=4, thinking off);
  e2e      Qwen3-Omni on the subset's concatenated 10-s audio (long_audio.selection.e2e, label-majority
           expansion), as the E2E rollouts.
Selectors (--model): text (ModernBERT, captions), audio-bi / audio-none (MSCLAP-10s on each 10-s chunk; full
fine-tuning as in train_scorer.py). The 12 subsets are drawn from the policy (Gumbel-top-B on scores / tau,
i.e. Plackett-Luce) instead of uniformly at random, and the update is RLOO (advantage = reward - mean of the
other 11 in its (window, budget) group) with a KL penalty to the starting policy.

tau is calibrated once at the start so the initial policy puts --target-topb-mass of its probability on its
own top-4 (the regressor's scores are small: at tau = 1 sampling would be ~uniform).

Description F1 in the loop: OLMo-3-7B atomic facts from a vLLM OpenAI-compatible server (--fact-server),
BART-MNLI entailment (--nli-device), both cached; same metric as long_audio/selection/desc_reward.py.

Checkpointing (every --eval-every steps, and at step 0 = the regressor): the policy's own top-B subsets on a
fixed set of --val-check-windows full Ego4D val windows, at every budget, are run through the same LLM and
scored with the same reward; best.pt = highest mean val top-B reward among the RL checkpoints (the step-0
regressor is logged as the reference but is never selected; --keep-init-as-candidate restores the old rule).
Every check's weights are also kept as step_<N>.pt for post-hoc selection. Val Spearman on the v2 val rollouts is
logged as a diagnostic. best.pt is scored on --score-windows (scores.jsonl), last.pt too (scores_last.jsonl).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from long_audio.selection.additive import AdditiveScorer, CaptionEncoder, centered_r2, length_matrix
from long_audio.selection.desc_reward import Vocab, covered, direction_keys, f1_from_counts, pred_atoms, window_gt_atoms
from long_audio.selection.rl import gumbel_topk, pl_log_prob, rloo_advantages
from long_audio.selection.scorer import build_prompt, frame_accuracy_reward, score_selection
from long_audio.selection.windows import read_windows

EGO4D_MANIFEST = REPO_ROOT / "long_audio/datasets/ego4d/annotated_manifest.json"


def scaled_budget(b_full, n, n_full=60):
    return min(n, max(1, round(b_full * n / n_full)))


class DescReward:
    """Window-level description F1 (fact server + BART-MNLI), cached across steps."""

    def __init__(self, server, model_id, device="cuda:0"):
        import requests

        from long_audio.eval.description.afg import BM25DemoRetriever, afg_messages, load_demons, parse_facts
        from long_audio.eval.description.nli import BartMNLI
        self.requests, self.afg_messages, self.parse_facts = requests, afg_messages, parse_facts
        self.retriever = BM25DemoRetriever(load_demons())
        self.url, self.model_id = server.rstrip("/") + "/v1/chat/completions", model_id
        self.nli = BartMNLI(batch_size=512, max_length=128, device=device)
        if self.nli.device.startswith("cuda"):
            self.nli.model.half()
        self.videos = {v["uid"]: v for v in json.loads(EGO4D_MANIFEST.read_text())["videos"]}
        self.facts, self.probs, self.gt = {}, {}, {}
        self.vocab = Vocab()
        self.pool = ThreadPoolExecutor(64)

    def _facts_one(self, desc):
        sent, facts = self.retriever.top1(desc)
        body = {"model": self.model_id, "messages": self.afg_messages(desc, sent, facts), "temperature": 0.0,
                "max_tokens": 128, "seed": 42}
        for attempt in range(5):
            try:
                r = self.requests.post(self.url, json=body, timeout=300)
                r.raise_for_status()
                return self.parse_facts(r.json()["choices"][0]["message"]["content"])
            except Exception:
                time.sleep(2 * (attempt + 1))
        return []

    def __call__(self, items):
        """items: [(window, segments)] -> [desc F1]."""
        new = sorted({s["description"] for _, segs in items for s in segs
                      if s.get("description") and s["description"] not in self.facts})
        for d, f in zip(new, self.pool.map(self._facts_one, new)):
            self.facts[d] = f
        structs = []
        for w, segs in items:
            if w["window_id"] not in self.gt:
                self.gt[w["window_id"]] = window_gt_atoms(self.videos[w["uid"]], w["start_s"], w["start_s"] + w["duration_s"])
            pa = pred_atoms(segs, self.facts)
            st = []
            for gt in self.gt[w["window_id"]].values():
                rk, rh = direction_keys(gt, pa, self.vocab)
                pk, ph = direction_keys(pa, gt, self.vocab)
                st.append((rk, rh, len(gt), pk, ph, len(pa)))
            structs.append(st)
        need = sorted({int(k) for st in structs for rk, _, _, pk, _, _ in st for k in np.concatenate([rk, pk])}
                      - self.probs.keys())
        if need:
            texts = self.vocab.texts
            pr = self.nli.entail_probs([(texts[k >> 32], texts[k & 0xFFFFFFFF]) for k in need])
            self.probs.update(zip(need, pr))
        out = []
        for st in structs:
            rc = gn = ps = pn = 0
            for rk, rh, n_gt, pk, ph, n_pa in st:
                rc += covered(n_gt, rh, np.array([self.probs[int(k)] for k in rk]))
                ps += covered(n_pa, ph, np.array([self.probs[int(k)] for k in pk]))
                gn += n_gt
                pn += n_pa
            out.append(f1_from_counts(rc, gn, ps, pn)["desc_f1"])
        return out


def frame_accuracy_raster(segments, window):
    from scripts.selection.generate_rollouts import frame_accuracy_raster as f
    return f(segments, window)


def safe_facc(segs, w):
    try:
        return frame_accuracy_reward(segs, w)
    except (AssertionError, ValueError):
        return frame_accuracy_raster(segs, w)


class Gemma:
    """Cascade rollouts: (window, subset) -> (fAcc, expanded segments)."""

    def __init__(self, max_model_len, gpu_mem, max_new_tokens):
        from vllm import SamplingParams

        from long_audio.inference.models.vllm_text import Gemma4_31BTextAdapter
        self.adapter = Gemma4_31BTextAdapter(max_model_len=max_model_len, gpu_memory_utilization=gpu_mem)
        self.adapter.load()
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def __call__(self, items):
        built = [build_prompt(w, sub, time_unit="second", with_description=True) for w, sub in items]
        outs = self.adapter._llm.chat([[{"role": "user", "content": pr}] for pr, _ in built], sampling_params=self.sp,
                                      chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        res = []
        for (w, _), (_, clips), o in zip(items, built, outs):
            text = o.outputs[0].text if o.outputs else ""
            try:
                sc = score_selection(text, w, clips)
                res.append((sc["reward"], sc["segments"]))
            except (AssertionError, ValueError):
                from long_audio.selection.scorer import parse_and_expand
                segs = parse_and_expand(text, w, clips, time_unit="second")
                res.append((frame_accuracy_raster(segs, w), segs))
        return res


class QwenE2E:
    """E2E rollouts as generate_rollouts.py --arch e2e: concatenated subset audio -> Qwen3-Omni."""

    def __init__(self, model, tp, gpu_mem, max_new_tokens, max_num_seqs=64):
        from long_audio.selection.audio_scorer import manifest_audio
        from scripts.run_e2e import load_adapter
        self.manifest_audio = manifest_audio
        self.adapter = load_adapter(model, max_num_seqs=max_num_seqs)
        self.adapter.gpu_memory_utilization = gpu_mem
        self.adapter.tensor_parallel_size = tp
        self.adapter.load()
        self.max_new_tokens = max_new_tokens
        self.pool = ThreadPoolExecutor(16)

    def _prep(self, item):
        from long_audio.inference.skim import read_skim_audio
        from long_audio.selection.e2e import SR, e2e_prompt, skim_plan, window_subset_clips
        w, sub = item
        rel, src = window_subset_clips(w, sub)
        plan = skim_plan(w["dataset"], 0.0, rel[-1].skim_end_s)
        path, offset = self.manifest_audio(w["dataset"])[w["uid"]]
        return rel, plan, e2e_prompt(w["dataset"], plan), read_skim_audio(path, src, sr=SR, audio_offset_s=offset)

    def __call__(self, items):
        from long_audio.selection.e2e import SR, parse_expand
        prep = list(self.pool.map(self._prep, items))
        outs = self.adapter.generate_batch([a for *_, a in prep], SR, [pr for _, _, pr, _ in prep], decoder="freeform",
                                           max_new_tokens=self.max_new_tokens, temperature=0.0)
        res = []
        for (w, _), (rel, plan, pr, _), o in zip(items, prep, outs):
            segs = parse_expand(o.raw_text, w["dataset"], plan, rel, prompt=pr)
            res.append((safe_facc(segs, w), segs))
        return res


class Selector:
    """Scorer + its window inputs (caption strings, or 10-s audio chunks loaded in background threads)."""

    def __init__(self, kind, init_path, device):
        from scripts.selection.train_scorer import build_model
        self.kind, self.device = kind, device
        self.model, self.enc_params, self.head_params = build_model(kind, device)
        self.model.load_state_dict(torch.load(init_path, map_location=device))
        self.model.eval()  # no dropout: the same scores are used for sampling and for the policy gradient
        # frozen copy of the starting policy (the MSCLAP encoder holds a module reference, so no deepcopy)
        self.init_model = build_model(kind, device)[0]
        self.init_model.load_state_dict(torch.load(init_path, map_location=device))
        self.init_model.eval()
        for q in self.init_model.parameters():
            q.requires_grad_(False)
        self.pool = ThreadPoolExecutor(8)
        self.cache = {}

    def inputs(self, windows, keep=False):
        if self.kind == "text":
            return [[c["description"] for c in w["captions"]] for w in windows]
        from long_audio.selection.audio_scorer import window_chunks
        todo = [w for w in windows if w["window_id"] not in self.cache]
        loaded = dict(zip([w["window_id"] for w in todo], self.pool.map(lambda w: torch.from_numpy(window_chunks(w)), todo)))
        out = [self.cache.get(w["window_id"], loaded.get(w["window_id"])) for w in windows]
        if keep:
            self.cache.update(loaded)
        return out

    def scores(self, model, x):
        if self.kind == "text":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(x).float()
        return model(x.to(self.device, non_blocking=True)).float()


def calibrate_tau(sel, windows, target, b=4):
    """tau such that the policy's own top-b items carry `target` probability on average (full windows)."""
    ws = [w for w in windows if len(w["captions"]) == 60]
    with torch.no_grad():
        S = [sel.scores(sel.model, x) for x in sel.inputs(ws)]

    def mass(tau):
        return float(np.mean([torch.softmax(s / tau, 0).topk(b).values.sum().item() for s in S]))
    lo, hi = 1e-4, 10.0
    for _ in range(40):
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if mass(mid) < target else (mid, hi)
    return (lo * hi) ** 0.5, mass((lo * hi) ** 0.5)


def load_val(windows_path, rollouts_path, lam, budgets):
    """v2 val rollouts (random subsets) at the training budgets, for the Spearman diagnostic."""
    windows = {w["window_id"]: w for w in read_windows(windows_path)}
    rows = [json.loads(l) for l in Path(rollouts_path).read_text().splitlines() if l.strip()]
    desc = [json.loads(l) for l in Path(rollouts_path).with_suffix(".desc.jsonl").read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r, d in zip(rows, desc):
        n = len(windows[r["window_id"]]["captions"])
        if r["kind"] == "random" and r["budget"] in {scaled_budget(b, n) for b in budgets}:
            by[r["window_id"]].append((r["subset"], r["budget"], r["reward"] + lam * d["desc_f1"]))
    out = []
    for wid, rs in by.items():
        w = windows[wid]
        subs, buds, rew = zip(*rs)
        out.append((w, np.array(buds), np.array(rew), length_matrix(w, list(subs))))
    return out


@torch.no_grad()
def val_spearman(sel, val):
    preds, targets = [], []
    for k in range(0, len(val), 16):
        part = val[k:k + 16]
        for (w, buds, rew, x), xin in zip(part, sel.inputs([v[0] for v in part])):
            p = (x.to(sel.device) @ sel.scores(sel.model, xin)).cpu().numpy()
            for b in np.unique(buds):
                m = buds == b
                preds.append(p[m])
                targets.append(rew[m])
    return centered_r2(preds, targets)


@torch.no_grad()
def val_topb_reward(sel, windows, budgets, rollout, desc_reward, lam):
    """The policy's own top-B subsets on fixed full val windows -> mean reward (overall and per budget)."""
    items, buds = [], []
    for w, x in zip(windows, sel.inputs(windows, keep=True)):
        s = sel.scores(sel.model, x)
        for b in budgets:
            items.append((w, sorted(s.topk(b).indices.tolist())))
            buds.append(b)
    res = rollout(items)
    facc = np.array([r[0] for r in res])
    desc = np.array(desc_reward([(w, r[1]) for (w, _), r in zip(items, res)]))
    rew = facc + lam * desc
    buds = np.array(buds)
    return {"reward": float(rew.mean()), "facc": float(facc.mean()), "desc_f1": float(desc.mean()),
            "by_budget": {int(b): float(rew[buds == b].mean()) for b in budgets},
            "subsets": [[w["window_id"], sub] for w, sub in items]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--init", type=Path, required=True, help="v2 regressor model.pt (with metrics.json next to it).")
    p.add_argument("--model", choices=["text", "audio-bi", "audio-none"], default="text")
    p.add_argument("--arch", choices=["cascade", "e2e"], default="cascade")
    p.add_argument("--llm", default="qwen3-omni", help="E2E: scripts/run_e2e.py MODELS key.")
    p.add_argument("--tp", type=int, default=4, help="E2E vLLM tensor parallel size (cascade Gemma is always TP=4).")
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--val-windows", type=Path, required=True)
    p.add_argument("--val-rollouts", type=Path, required=True)
    p.add_argument("--val-check-windows", type=int, default=100, help="Fixed full val windows for checkpointing.")
    p.add_argument("--score-windows", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--k", type=int, default=12)
    p.add_argument("--windows-per-step", type=int, default=8)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--lr-encoder", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.1)
    p.add_argument("--target-topb-mass", type=float, default=0.4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--fact-server", default="http://127.0.0.1:8100")
    p.add_argument("--fact-model", default="allenai/Olmo-3-7B-Instruct")
    p.add_argument("--gpu-mem", type=float, default=0.62)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=None, help="Default 2048 cascade / 4096 E2E.")
    p.add_argument("--scorer-device", default="cuda:0")
    p.add_argument("--nli-device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-init-as-candidate", action="store_true",
                   help="Let the step-0 regressor win the checkpoint selection (old rule).")
    args = p.parse_args()
    if args.arch == "e2e" and args.model == "text":
        p.error("E2E systems have no captions: use an audio selector")
    max_new = args.max_new_tokens or (4096 if args.arch == "e2e" else 2048)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = args.scorer_device
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    lam = json.loads((args.init.parent / "metrics.json").read_text())["lam"]
    train_w = [w for w in read_windows(args.windows) if len(w["captions"]) >= 2]
    val = load_val(args.val_windows, args.val_rollouts, lam, args.budgets)
    full_val = sorted((w for w in read_windows(args.val_windows) if len(w["captions"]) == 60), key=lambda w: w["window_id"])
    check_w = sorted(random.Random(1234).sample(full_val, min(args.val_check_windows, len(full_val))),
                     key=lambda w: w["window_id"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "val_check_windows.json").write_text(json.dumps([w["window_id"] for w in check_w]))
    log = (args.out / "train_log.jsonl").open("a")

    sel = Selector(args.model, args.init, dev)
    model = sel.model
    init = sel.init_model
    tau, m0 = calibrate_tau(sel, rng.sample(train_w, min(200, len(train_w))), args.target_topb_mass)
    v0 = val_spearman(sel, val)
    print(f"lam {lam:.3f} tau {tau:.5f} (top-4 mass {m0:.2f}); step 0 val spearman {v0['spearman']:.4f}", flush=True)

    torch.cuda.empty_cache()  # vLLM sizes its pool from the free memory on every GPU it uses
    desc_reward = DescReward(args.fact_server, args.fact_model, device=args.nli_device)
    if args.arch == "e2e":
        rollout = QwenE2E(args.llm, args.tp, args.gpu_mem, max_new)
    else:
        rollout = Gemma(args.max_model_len, args.gpu_mem, max_new)
    t0 = time.time()
    c0 = val_topb_reward(sel, check_w, args.budgets, rollout, desc_reward, lam)
    print(f"step 0 val top-B reward {c0['reward']:.4f} (fAcc {c0['facc']:.4f}, desc {c0['desc_f1']:.4f}; "
          f"{time.time() - t0:.0f}s)", flush=True)
    log.write(json.dumps({"step": 0, "tau": tau, "lam": lam, **{f"val_{k}": v for k, v in v0.items()},
                          **{f"check_{k}": v for k, v in c0.items()}}) + "\n")
    log.flush()
    best, best_step = (c0["reward"], 0) if args.keep_init_as_candidate else (float("-inf"), None)
    if args.keep_init_as_candidate:
        torch.save(model.state_dict(), args.out / "best.pt")

    opt = torch.optim.AdamW([{"params": sel.enc_params, "lr": args.lr_encoder},
                             {"params": sel.head_params, "lr": args.lr_head}], weight_decay=0.01)
    order = list(range(len(train_w)))
    rng.shuffle(order)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        batch = [train_w[order[((step - 1) * args.windows_per_step + i) % len(train_w)]]
                 for i in range(args.windows_per_step)]
        xs = sel.inputs(batch)
        groups, items = [], []  # groups: (window index, budget, orders, item slice)
        for wi, (w, x) in enumerate(zip(batch, xs)):
            with torch.no_grad():
                s = sel.scores(model, x) / tau
            n = len(w["captions"])
            for b in sorted({scaled_budget(b, n) for b in args.budgets}):
                orders = gumbel_topk(s, b, args.k, gen)
                start = len(items)
                items += [(w, sorted(o.tolist())) for o in orders]
                groups.append((wi, b, orders, slice(start, len(items))))
        res = rollout(items)
        facc = np.array([r[0] for r in res])
        desc = np.array(desc_reward([(w, r[1]) for (w, _), r in zip(items, res)]))
        reward = torch.tensor(facc + lam * desc, dtype=torch.float32, device=dev)

        opt.zero_grad()
        pg_tot = kl_tot = 0.0
        for wi, (w, x) in enumerate(zip(batch, xs)):
            s = sel.scores(model, x) / tau
            with torch.no_grad():
                s0 = sel.scores(init, x) / tau
            pg = 0.0
            for gwi, b, orders, sl in groups:
                if gwi == wi:
                    pg = pg - (rloo_advantages(reward[sl]) * pl_log_prob(s, orders)).mean()
            kl = F.kl_div(F.log_softmax(s0, 0), F.log_softmax(s, 0), log_target=True, reduction="sum")
            loss = (pg + args.kl_beta * kl) / len(batch)
            loss.backward()
            pg_tot += float(pg) / len(batch)
            kl_tot += float(kl) / len(batch)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        by_b = defaultdict(list)
        for gwi, b, orders, sl in groups:
            by_b[b].append(float(reward[sl].mean()))
        rec = {"step": step, "reward": float(reward.mean()), "facc": float(facc.mean()), "desc_f1": float(desc.mean()),
               "pg_loss": pg_tot, "kl": kl_tot, "n_prompts": len(items),
               "reward_by_budget": {int(b): float(np.mean(v)) for b, v in sorted(by_b.items())}, "sec": time.time() - t0}
        if step % args.eval_every == 0 or step == args.steps:
            rec.update({f"val_{k}": x for k, x in val_spearman(sel, val).items()})
            c = val_topb_reward(sel, check_w, args.budgets, rollout, desc_reward, lam)
            rec.update({f"check_{k}": v for k, v in c.items() if k != "subsets"})
            torch.save(model.state_dict(), args.out / f"step_{step}.pt")
            if c["reward"] > best:
                best, best_step = c["reward"], step
                torch.save(model.state_dict(), args.out / "best.pt")
        torch.save(model.state_dict(), args.out / "last.pt")
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    for ckpt, name in (("best.pt", "scores.jsonl"), ("last.pt", "scores_last.jsonl")):
        model.load_state_dict(torch.load(args.out / ckpt, map_location=dev))
        with torch.no_grad(), (args.out / name).open("w") as f:
            for path in args.score_windows:
                ws = read_windows(path)
                for k in range(0, len(ws), 16):
                    part = ws[k:k + 16]
                    for w, x in zip(part, sel.inputs(part)):
                        f.write(json.dumps({"window_id": w["window_id"],
                                            "scores": [round(float(v), 6) for v in sel.scores(model, x)]}) + "\n")
    (args.out / "metrics.json").write_text(json.dumps({
        "config": {k: str(v) for k, v in vars(args).items()}, "lam": lam, "tau": tau,
        "best_check_reward": best, "best_step": best_step, "init_check_reward": c0["reward"],
        "init_check": {k: v for k, v in c0.items() if k != "subsets"}, "init_val_spearman": v0["spearman"]}, indent=2))
    print(f"best val top-B reward {best:.4f} at step {best_step} (init {c0['reward']:.4f}) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
