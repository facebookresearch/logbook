# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Dump MS-CLAP (2023) audio embeddings over the full SINS stream.

One embedding per non-overlapping clip of msclap's native clip size
(``duration: 7`` in ``config_2023.yml`` → 7 s), covering the whole
``mono.flac`` (~149 h → ~76.6k clips). The final partial clip is kept and
repeat-padded to 7 s (msclap's own convention for short clips); its true
end is recorded in ``end_s``.

Why not ``CLAP.get_audio_embeddings``: it takes file paths, and for any
clip longer than 7 s ``load_audio_into_tensor`` takes an unseeded RANDOM
7-s crop. Feeding the encoder exactly 7-s clips directly is deterministic
and needs no per-clip tempfiles.

Embeddings are the raw ``audio_encoder`` projection output (1024-d,
LayerNorm'd, NOT L2-normalized — msclap normalizes inside
``compute_similarity``). L2-normalize downstream if you need cosine.

Audio is streamed in batches (the full stream is ~34 GB as float32) and
resampled 16 kHz → 44.1 kHz on-device, contiguously per batch.

Requires the las-enclap venv (msclap installed) + a GPU.

Output (``.npz``):
    embeddings  float32 (N, 1024)
    start_s     float64 (N,)
    end_s       float64 (N,)
    meta        JSON string (audio_path, clip_s, sr, ...)

Usage:
    python scripts/dump_msclap_embeddings.py \
        --output runs/msclap_embeddings/sins_7s.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from long_audio.datasets.sins import SINSDataset  # noqa: E402


def _repeat_pad(x: np.ndarray, length: int) -> np.ndarray:
    reps = math.ceil(length / len(x))
    return np.tile(x, reps)[:length]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "SINS"))
    p.add_argument("--output", default=str(REPO_ROOT / "runs" / "msclap_embeddings" / "sins_7s.npz"))
    p.add_argument("--batch-size", type=int, default=128, help="clips per forward pass")
    p.add_argument("--device", default="cuda")
    p.add_argument("--model-fp", default=None, help="local CLAP_weights_2023.pth (default: HF hub download)")
    args = p.parse_args()

    import torch
    import torchaudio.transforms as T
    from msclap import CLAP

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    clap = CLAP(model_fp=args.model_fp, version="2023", use_cuda=use_cuda)
    encoder = clap.clap.audio_encoder.eval()
    sr_model = clap.args.sampling_rate  # 44100
    clip_s = clap.args.duration  # 7
    clip_model = clip_s * sr_model

    item = next(SINSDataset(args.data_dir).iter_items())
    sr_in = item.sample_rate
    info = soundfile.info(str(item.audio_path))
    assert info.samplerate == sr_in, (info.samplerate, sr_in)
    assert info.channels == 1, f"expected mono, got {info.channels} channels"
    total_in = min(info.frames, round(item.duration * sr_in))
    clip_in = clip_s * sr_in
    n_clips = math.ceil(total_in / clip_in)
    resample = T.Resample(sr_in, sr_model).to(device)

    print(f"[msclap-emb] {item.audio_path}: {total_in / sr_in:.1f}s @ {sr_in} Hz → "
          f"{n_clips} × {clip_s}s clips; device={device}", flush=True)

    embeddings = np.zeros((n_clips, encoder.projection.linear2.out_features), dtype=np.float32)
    t0 = time.time()
    with soundfile.SoundFile(str(item.audio_path)) as f, torch.inference_mode():
        for b0 in range(0, n_clips, args.batch_size):
            b1 = min(b0 + args.batch_size, n_clips)
            n_read = min(b1 * clip_in, total_in) - b0 * clip_in
            x = f.read(n_read, dtype="float32")
            assert len(x) == n_read, f"short read at clip {b0}: {len(x)} < {n_read}"

            # Only the very last clip can be partial.
            n_full = n_read // clip_in
            tail = x[n_full * clip_in:]
            if len(tail):
                x = np.concatenate([x[:n_full * clip_in], _repeat_pad(tail, clip_in)])

            # Resample the batch as one contiguous signal (no seams between
            # clips), then split. clip_in → clip_model maps exactly.
            y = resample(torch.from_numpy(x).to(device).unsqueeze(0)).squeeze(0)
            y = y[: (b1 - b0) * clip_model].reshape(b1 - b0, clip_model)

            emb = encoder(y)[0]  # (B, D)
            embeddings[b0:b1] = emb.float().cpu().numpy()

            if (b0 // args.batch_size) % 50 == 0 or b1 == n_clips:
                el = time.time() - t0
                print(f"[msclap-emb] {b1}/{n_clips} clips  {el:.0f}s elapsed  "
                      f"eta {el / b1 * (n_clips - b1):.0f}s", flush=True)

    start_s = np.arange(n_clips, dtype=np.float64) * clip_s
    end_s = np.minimum(start_s + clip_s, total_in / sr_in)
    meta = {
        "dataset": "sins",
        "audio_path": str(item.audio_path),
        "duration_s": total_in / sr_in,
        "input_sample_rate": sr_in,
        "model": "msclap-2023",
        "model_sample_rate": sr_model,
        "clip_s": clip_s,
        "l2_normalized": False,
        "last_clip_padded": bool(total_in % clip_in),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, embeddings=embeddings, start_s=start_s, end_s=end_s, meta=json.dumps(meta))
    print(f"[msclap-emb] wrote {out}  embeddings={embeddings.shape}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
