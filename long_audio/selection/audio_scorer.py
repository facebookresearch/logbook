# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Audio-in, score-out caption-selection model on 10-s chunks (MSCLAP-2023, hop 441).

Each window caption i covers window-relative [start_s_i, end_s_i) (10 s on the AF3 grid);
its audio is read from the manifest FLAC (16 kHz, manifest time = FLAC time - offset),
repeat-padded to 10 s, resampled to 44.1 kHz and encoded by the MSCLAP-2023 audio encoder
(HTSAT + projection). HTSAT takes at most spec_size * freq_ratio = 1024 frames; 7 s at hop
320 is ~965 frames, 10 s would be ~1378, so the STFT hop is raised to 441 (10 s -> 1000
frames, same n_fft, mel filters, patch grid and weights; each frame spans 10 ms instead
of 7.3 ms). The 60 chunk embeddings of a window then go through a small bidirectional
transformer ("bi") or a per-chunk MLP ("none") to one usefulness score per chunk. The
whole stack (HTSAT, projection, context, head) is fine-tuned.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CHUNK_S = 10.0
SR_IN = 16000
SR_MODEL = 44100
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFESTS = {"ego4d": REPO_ROOT / "long_audio/datasets/ego4d/annotated_manifest.json",
             "egolife": REPO_ROOT / "datasets/egolife/manifest.json"}


@lru_cache(maxsize=None)
def manifest_audio(dataset: str) -> dict[str, tuple[str, float]]:
    """uid -> (FLAC path, audio_offset_s)."""
    m = json.loads(MANIFESTS[dataset].read_text())
    return {v["uid"]: (v["audio_path"], float(v.get("audio_offset_s", 0.0))) for v in m["videos"]}


def _repeat_pad(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def window_chunks(window: dict, chunk_s: float = CHUNK_S, sr: int = SR_IN) -> np.ndarray:
    """(n_captions, chunk_s * sr) float32 audio, one row per caption span (repeat-padded)."""
    import soundfile
    path, offset = manifest_audio(window["dataset"])[window["uid"]]
    n = int(chunk_s * sr)
    caps = window["captions"]
    a = int(round((offset + window["start_s"] + caps[0]["start_s"]) * sr))
    b = int(round((offset + window["start_s"] + caps[-1]["end_s"]) * sr))
    with soundfile.SoundFile(path) as f:
        assert f.samplerate == sr, (f.samplerate, path)
        f.seek(min(a, f.frames))
        x = f.read(max(0, b - a), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    out = np.zeros((len(caps), n), dtype=np.float32)
    for i, c in enumerate(caps):
        s = int(round((c["start_s"] - caps[0]["start_s"]) * sr))
        e = int(round((c["end_s"] - caps[0]["start_s"]) * sr))
        out[i] = _repeat_pad(x[s:e], n)
    return out


def set_stft_hop(encoder: nn.Module, hop: int) -> int:
    """Patch the torchlibrosa STFT convs (stride = hop) inside the encoder; returns #patched."""
    n = 0
    for name, mod in encoder.named_modules():
        if isinstance(mod, nn.Conv1d) and ("conv_real" in name or "conv_imag" in name):
            mod.stride = (hop,)
            n += 1
    return n


def load_msclap_encoder(hop: int = 441, model_fp: str | None = None) -> tuple[nn.Module, int]:
    """MSCLAP-2023 audio encoder (HTSAT + projection) with the STFT hop changed; returns (encoder, dim)."""
    from msclap import CLAP
    clap = CLAP(model_fp=model_fp, version="2023", use_cuda=False)
    enc = clap.clap.audio_encoder
    patched = set_stft_hop(enc, hop)
    if patched != 2:
        raise RuntimeError(f"expected 2 STFT convs to patch, found {patched}")
    return enc, enc.projection.linear2.out_features


class AudioChunkScorer(nn.Module):
    """chunks (n, 10 s @ 16 kHz) -> (n,) scores. context: "bi" (bidirectional transformer over the window),
    "causal" (same transformer with a causal mask: chunk j attends to chunks 0..j only), or "none" (MLP)."""

    def __init__(self, encoder: nn.Module, dim: int, context: str = "bi", d_model: int = 512,
                 n_layers: int = 2, n_heads: int = 8, max_chunks: int = 64, dropout: float = 0.1):
        super().__init__()
        import torchaudio.transforms as T
        self.encoder = encoder
        self.resample = T.Resample(SR_IN, SR_MODEL)
        self.context = context
        self.inp = nn.Sequential(nn.Linear(dim, d_model), nn.GELU(), nn.Dropout(dropout))
        if context in ("bi", "causal"):
            self.pos = nn.Parameter(torch.zeros(max_chunks, d_model))
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                               norm_first=True)
            self.ctx = nn.TransformerEncoder(layer, n_layers)
        elif context != "none":
            raise ValueError(context)
        self.head = nn.Linear(d_model, 1)

    def embed(self, chunks: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.resample(chunks))[0]

    def forward(self, chunks: torch.Tensor) -> torch.Tensor:
        h = self.inp(self.embed(chunks))
        if self.context == "bi":
            h = self.ctx((h + self.pos[:len(h)]).unsqueeze(0))[0]
        elif self.context == "causal":
            mask = nn.Transformer.generate_square_subsequent_mask(len(h), device=h.device)
            h = self.ctx((h + self.pos[:len(h)]).unsqueeze(0), mask=mask, is_causal=True)[0]
        return self.head(h).squeeze(-1)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]
