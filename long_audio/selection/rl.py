# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Gumbel-top-k subset sampling with Plackett-Luce log-probabilities, and RLOO advantages.

Adding i.i.d. Gumbel noise to scores s and taking the top-B indices (in decreasing
noisy order) is an exact sample of the first B items of a Plackett-Luce ranking. The
log-probability of that ordered draw,

    log p(pi) = sum_t [ s_{pi_t} - logsumexp_{j not in pi_<t} s_j ],

is differentiable in s, so REINFORCE with it is unbiased for any reward that depends
only on the selected set. RLOO: advantage of draw k = r_k - mean of the other K-1.
"""

from __future__ import annotations

import torch


def gumbel_topk(scores: torch.Tensor, k: int, n_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """(n_samples, k) ordered index draws from PL(scores)."""
    u = torch.rand(n_samples, scores.numel(), generator=generator, device=scores.device).clamp_(1e-9, 1 - 1e-9)
    g = -torch.log(-torch.log(u))
    return torch.topk(scores.detach().unsqueeze(0) + g, k, dim=1).indices


def pl_log_prob(scores: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
    """(n_samples,) log-probability of each ordered draw under PL(scores)."""
    n_samples, k = orders.shape
    mask = torch.zeros(n_samples, scores.numel(), dtype=torch.bool, device=scores.device)
    s = scores.unsqueeze(0).expand(n_samples, -1)
    lp = torch.zeros(n_samples, device=scores.device, dtype=scores.dtype)
    for t in range(k):
        avail = s.masked_fill(mask, float("-inf"))
        lp = lp + s.gather(1, orders[:, t:t + 1]).squeeze(1) - torch.logsumexp(avail, dim=1)
        mask = mask.scatter(1, orders[:, t:t + 1], True)
    return lp


def rloo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """r_k - mean_{j != k} r_j for a (K,) reward vector."""
    k = rewards.numel()
    return rewards - (rewards.sum() - rewards) / (k - 1)
