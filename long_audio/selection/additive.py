# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Additive reward model for caption selection (a linear "datamodel").

ModernBERT reads all captions of a window (``[CLS] c_1 [SEP] c_2 [SEP] ...``); each
caption's tokens are mean-pooled and a linear head gives a usefulness score u_i. A
subset S is predicted to earn r_hat(S) = b_w + sum_{i in S} u_i. The per-window
offset b_w is removed by centring within the window: over the M scored subsets of a
window, (r_hat - mean r_hat) is regressed onto (r - mean r) with squared error. This
is plain supervised regression on a fixed dataset of (window, subset, reward)
triples -- no sampling inside the gradient -- so held-out R^2 directly measures
whether captions predict the reward. Select by top-B of u.

Surrogates (``design_matrix``): "indicator" uses x_i(S) = 1[i in S] (pure additive);
"length" uses x_i(S) = len_i(S) / L, the share of the window that caption i stands for
after the skim expansion (kept caption -> next kept caption). The length form mirrors
frame accuracy (each kept caption's label is painted over its stretch), so u_i reads as
"how often Gemma labels the stretch this caption represents correctly".
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

DEFAULT_ENCODER = "answerdotai/ModernBERT-large"


class CaptionEncoder(nn.Module):
    """captions -> (n, d) per-caption embeddings (mean over each caption's tokens)."""

    def __init__(self, name: str = DEFAULT_ENCODER, max_length: int = 8192):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name)
        self.max_length = max_length
        self.dim = self.model.config.hidden_size

    def forward(self, captions: list[str]) -> torch.Tensor:
        ids, spans = [self.tok.cls_token_id], []
        for c in captions:
            piece = self.tok(c, add_special_tokens=False)["input_ids"]
            spans.append((len(ids), len(ids) + max(len(piece), 1)))
            ids += (piece or [self.tok.unk_token_id]) + [self.tok.sep_token_id]
        if len(ids) > self.max_length:
            raise ValueError(f"{len(ids)} tokens > max_length {self.max_length}")
        dev = next(self.model.parameters()).device
        h = self.model(input_ids=torch.tensor([ids], device=dev)).last_hidden_state[0]
        return torch.stack([h[a:b].mean(0) for a, b in spans])


class AdditiveScorer(nn.Module):
    """u_i = head(embed(caption_i | window)); ``encoder`` maps list[str] -> (n, d)."""

    def __init__(self, encoder: nn.Module, dim: int | None = None):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(dim or encoder.dim, 1)

    def forward(self, captions: list[str]) -> torch.Tensor:
        return self.head(self.encoder(captions)).squeeze(-1)


def subset_matrix(subsets: list[list[int]], n: int, device=None) -> torch.Tensor:
    """(M, n) 0/1 indicator matrix of the scored subsets."""
    x = torch.zeros(len(subsets), n, device=device)
    for m, s in enumerate(subsets):
        x[m, list(s)] = 1.0
    return x


def length_matrix(window: dict, subsets: list[list[int]], device=None) -> torch.Tensor:
    """(M, n): x[m, i] = share of the window caption i stands for under subset m (0 if not kept)."""
    from long_audio.selection.scorer import selection_clips
    x = torch.zeros(len(subsets), len(window["captions"]), device=device)
    for m, s in enumerate(subsets):
        for c in selection_clips(window, s):
            x[m, c.clip] = (c.win_end_s - c.win_start_s) / window["duration_s"]
    return x


def design_matrix(window: dict, subsets: list[list[int]], surrogate: str = "length", device=None) -> torch.Tensor:
    if surrogate == "indicator":
        return subset_matrix(subsets, len(window["captions"]), device)
    if surrogate == "length":
        return length_matrix(window, subsets, device)
    raise ValueError(surrogate)


def centered_loss(u: torch.Tensor, x: torch.Tensor | list[list[int]], rewards: torch.Tensor) -> torch.Tensor:
    """MSE between within-window-centred predicted (x @ u) and actual rewards.

    ``x``: (M, n) design matrix, or a list of subsets (indicator surrogate).
    """
    if not torch.is_tensor(x):
        x = subset_matrix(x, len(u), u.device)
    pred = x @ u
    return ((pred - pred.mean()) - (rewards - rewards.mean())).pow(2).mean()


def centered_r2(preds: list[np.ndarray], targets: list[np.ndarray]) -> dict:
    """Pooled within-window R^2 and Pearson r of centred predictions vs centred rewards, plus
    ``spearman``: rank correlation of predicted vs actual subset rewards computed inside each
    window, averaged over windows (scale-free; what matters for top-B selection)."""
    from scipy.stats import spearmanr
    rhos = [spearmanr(x, y).statistic for x, y in zip(preds, targets)
            if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0]
    spearman = float(np.mean(rhos)) if rhos else float("nan")
    p = np.concatenate([x - x.mean() for x in preds])
    t = np.concatenate([y - y.mean() for y in targets])
    ss_tot = float((t ** 2).sum())
    r2 = 1.0 - float(((t - p) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    pearson = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else float("nan")
    return {"r2": r2, "pearson": pearson, "spearman": spearman, "n": int(len(t))}


def grouped_centered_loss(u: torch.Tensor, x: torch.Tensor, rewards: torch.Tensor,
                          groups: torch.Tensor) -> torch.Tensor:
    """Centred MSE with centring inside each group (e.g. one group per budget of a window).

    ``groups``: (M,) integer group id per subset row; each group's predicted and actual
    rewards are de-meaned separately, so per-(window, budget) offsets drop out.
    """
    pred = x @ u
    g = torch.unique(groups, return_inverse=True)[1]
    k = int(g.max()) + 1
    cnt = torch.zeros(k, device=u.device, dtype=pred.dtype).index_add_(0, g, torch.ones_like(pred))
    pm = torch.zeros(k, device=u.device, dtype=pred.dtype).index_add_(0, g, pred) / cnt
    rm = torch.zeros(k, device=u.device, dtype=rewards.dtype).index_add_(0, g, rewards) / cnt
    return ((pred - pm[g]) - (rewards - rm[g])).pow(2).mean()
