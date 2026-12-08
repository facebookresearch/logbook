# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Window-level description F1 for caption-selection rollouts (Ego4D).

Same metric as scripts/eval_descriptions.py, restricted to one 10-min window:
predicted atoms are the OLMo atomic facts of each expanded segment's description
(window-relative span of that segment); GT atoms are the summary facts of every
annotator slice overlapping the window, clipped to it. BART-MNLI entailment over
time-overlapping pairs only; a hypothesis is covered if some premise entails it with
p > P_ENTAIL_THRESHOLD. Recall = covered GT / GT atoms, precision = supported pred /
pred atoms, both micro-pooled over passes; F1 = 2PR / (P + R) (0 if no pred atoms).

Pairs are handled as int64 keys (premise_id << 32 | hypothesis_id) over a shared text
vocabulary, so tens of millions of pairs can be de-duplicated and sharded cheaply.
"""

from __future__ import annotations

import numpy as np

from long_audio.eval.description.metrics import P_ENTAIL_THRESHOLD, Atom, overlaps


def window_gt_atoms(video: dict, start_s: float, end_s: float) -> dict[str, list[Atom]]:
    """{pass: [Atom]} of summary facts from slices overlapping [start_s, end_s), window-relative."""
    out = {}
    for pkey, p in video["passes"].items():
        atoms = []
        for slc in p["slices"]:
            s, e = float(slc["start"]), float(slc["end"])
            if s < end_s and start_s < e:
                atoms += [Atom(text=f, start=max(s, start_s) - start_s, end=min(e, end_s) - start_s)
                          for f in slc["facts"]]
        out[pkey] = atoms
    return out


def pred_atoms(segments: list[dict], facts: dict[str, list[str]]) -> list[Atom]:
    """Atoms of every described segment (window-relative spans)."""
    return [Atom(text=f, start=s["start"], end=s["end"])
            for s in segments if s.get("description") for f in facts.get(s["description"], [])]


class Vocab:
    def __init__(self):
        self.ids: dict[str, int] = {}
        self.texts: list[str] = []

    def __call__(self, text: str) -> int:
        i = self.ids.get(text)
        if i is None:
            i = self.ids[text] = len(self.texts)
            self.texts.append(text)
        return i


def direction_keys(hyps: list[Atom], prems: list[Atom], vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping (premise, hypothesis) pairs -> (int64 keys, hypothesis index per pair)."""
    keys, hidx = [], []
    for hi, h in enumerate(hyps):
        hid = vocab(h.text)
        for p in prems:
            if overlaps(h, p):
                keys.append((vocab(p.text) << 32) | hid)
                hidx.append(hi)
    return np.asarray(keys, dtype=np.int64), np.asarray(hidx, dtype=np.int64)


def covered(n_hyps: int, hidx: np.ndarray, probs: np.ndarray, threshold: float = P_ENTAIL_THRESHOLD) -> int:
    """Number of hypotheses with at least one premise above threshold."""
    if n_hyps == 0 or len(hidx) == 0:
        return 0
    best = np.full(n_hyps, -1.0)
    np.maximum.at(best, hidx, probs)
    return int((best > threshold).sum())


def f1_from_counts(rec_cov: int, gt_n: int, prec_sup: int, pred_n: int) -> dict:
    r = rec_cov / gt_n if gt_n else 0.0
    p = prec_sup / pred_n if pred_n else 0.0
    return {"desc_p": p, "desc_r": r, "desc_f1": 2 * p * r / (p + r) if p + r > 0 else 0.0}
