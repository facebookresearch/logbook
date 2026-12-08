# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import itertools

import pytest
import torch

from long_audio.selection.rl import gumbel_topk, pl_log_prob, rloo_advantages


def test_pl_log_prob_normalised_over_ordered_draws():
    s = torch.tensor([0.5, -1.0, 2.0, 0.0])
    orders = torch.tensor(list(itertools.permutations(range(4), 2)))
    assert float(pl_log_prob(s, orders).exp().sum()) == pytest.approx(1.0, abs=1e-5)


def test_gumbel_topk_samples_plackett_luce():
    s = torch.tensor([0.5, -1.0, 2.0, 0.0])
    orders = torch.tensor(list(itertools.permutations(range(4), 2)))
    probs = pl_log_prob(s, orders).exp()
    draws = gumbel_topk(s, 2, 100000, torch.Generator().manual_seed(0))
    counts = {tuple(o): 0 for o in orders.tolist()}
    for o in draws.tolist():
        counts[tuple(o)] += 1
    assert max(abs(counts[tuple(o)] / 100000 - float(p)) for o, p in zip(orders.tolist(), probs)) < 0.01


def test_rloo_and_gradient():
    assert rloo_advantages(torch.tensor([1.0, 0.0, 0.0, 1.0])).tolist() == pytest.approx([2 / 3, -2 / 3, -2 / 3, 2 / 3])
    s = torch.zeros(5, requires_grad=True)
    pl_log_prob(s, torch.tensor([[0, 1]])).sum().backward()
    assert s.grad is not None and s.grad[0] > 0
