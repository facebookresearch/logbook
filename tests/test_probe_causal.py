# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import probe_msclap_boundaries as P  # noqa: E402


@pytest.mark.parametrize("name", ["conv-k9", "conv-dil", "conv-dil32", "linear-pair"])
def test_causal_probe_ignores_future_clips(name):
    torch.manual_seed(0)
    cls, kw = P.PROBES[name]
    model = cls(16, causal=True, **kw).eval()
    e = torch.randn(1, 300, 16)
    j = 120  # edge j|j+1 may use clips <= j+1
    e2 = e.clone()
    e2[:, j + 2:] = torch.randn_like(e2[:, j + 2:])
    out, out2 = model(e), model(e2)
    assert out.shape == (1, 299)
    assert torch.allclose(out[:, :j + 1], out2[:, :j + 1], atol=1e-6)
    assert not torch.allclose(out[:, j + 1:], out2[:, j + 1:])


def test_centred_probe_sees_future():
    torch.manual_seed(0)
    cls, kw = P.PROBES["conv-dil"]
    model = cls(16, causal=False, **kw).eval()
    e = torch.randn(1, 300, 16)
    e2 = e.clone()
    e2[:, 140:] = torch.randn_like(e2[:, 140:])
    assert not torch.allclose(model(e)[:, :120], model(e2)[:, :120])


def test_window_boundaries_midpoint_and_change():
    raw = {"slices": [{"start": "0", "end": "300"}, {"start": "270", "end": "570"}, {"start": "540", "end": "840"}],
           "actions": [{"start": 0, "end": 285, "event": "a"}, {"start": 285, "end": 840, "event": "b"}]}
    assert P._window_boundaries(raw) == [(285.0, True), (555.0, False)]
