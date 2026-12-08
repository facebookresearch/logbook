# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Dump per-video MSCLAP boundary novelty scores for ego4d / egolife.

For each video in the eval set, encode the full audio into non-overlapping
7-s MSCLAP windows, then compute the pooled per-candidate cosine distance
(see long_audio.boundary.msclap_score — BEST_POOL="avg", BEST_K=45 by
default, matching notebooks/msclap_boundary.ipynb's best bF1 on SINS).

Output:
    runs/<RUN_TS>/msclap_scores/<dataset>/scores.jsonl   # 1 line per uid:
        {"uid": "...", "dist": [0.00, 0.01, ...]}        # len = n_clips - 1
    runs/<RUN_TS>/msclap_scores/<dataset>/meta.json      # pool, K, stride, model-id, git-sha
    runs/<RUN_TS>/msclap_scores/<dataset>/embeddings/<uid>.npy  # with --save-embeddings:
        float32 (n_clips, 1024) raw audio_encoder output, clip k = manifest [7k, 7k+7)

Downstream: the cosine (boundary-based) skim model reads these scores
(scripts/selection/calibrate_skim7.py sets its thresholds per budget).

Requires an MSCLAP-capable venv (e.g. las-enclap) and a GPU.

Usage:
    python scripts/data/dump_msclap_boundary_scores.py \\
        --dataset ego4d --output-root runs/logbook-v1-20261019T212519Z/msclap_scores
    python scripts/data/dump_msclap_boundary_scores.py \\
        --dataset egolife --output-root runs/logbook-v1-20261019T212519Z/msclap_scores
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from long_audio.boundary.msclap_score import (
    BEST_K,
    BEST_POOL,
    pooled_boundary_distance,
)


def _repeat_pad(x: np.ndarray, length: int) -> np.ndarray:
    reps = math.ceil(length / len(x))
    return np.tile(x, reps)[:length]


def _load_videos(dataset: str, manifest_path: Path | None, split: str = "test"):
    if dataset == "ego4d":
        from long_audio.datasets.ego4d import Ego4DDataset
        mp = manifest_path or Path("datasets/ego4d/annotated_manifest.json")
        ds = Ego4DDataset.eval_set(mp, split=split)
        return ds.videos
    if dataset == "egolife":
        from long_audio.datasets.egolife.dataset import EgoLifeDataset
        mp = manifest_path or Path("datasets/egolife/manifest.json")
        return EgoLifeDataset.eval_set(mp).videos
    raise ValueError(f"unknown dataset {dataset!r}")


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _encode_video(
    audio_path: Path, *, encoder, resample, device: str, sr_in: int, sr_model: int,
    clip_s: int, batch_size: int, audio_offset_s: float = 0.0, duration_s: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return (embeddings[N, D], encoded_duration_s). Repeat-pads final clip.

    Encodes the manifest window: starts at ``audio_offset_s`` into the FLAC and
    covers ``duration_s`` (default: to end of file), so clip k spans manifest
    time [k*clip_s, (k+1)*clip_s) -- the grid Stage-A captions and eval use.
    """
    import torch
    info = soundfile.info(str(audio_path))
    assert info.samplerate == sr_in, (info.samplerate, sr_in, audio_path)
    assert info.channels == 1, f"expected mono, got {info.channels} for {audio_path}"
    offset_in = int(round(audio_offset_s * sr_in))
    assert offset_in < info.frames, f"audio_offset_s={audio_offset_s} past end of {audio_path}"
    total_in = int(info.frames) - offset_in
    if duration_s is not None:
        total_in = min(total_in, int(round(duration_s * sr_in)))
    clip_in = clip_s * sr_in
    clip_model = clip_s * sr_model
    n_clips = math.ceil(total_in / clip_in)
    d_out = encoder.projection.linear2.out_features
    embeddings = np.zeros((n_clips, d_out), dtype=np.float32)
    with soundfile.SoundFile(str(audio_path)) as f, torch.inference_mode():
        f.seek(offset_in)
        for b0 in range(0, n_clips, batch_size):
            b1 = min(b0 + batch_size, n_clips)
            n_read = min(b1 * clip_in, total_in) - b0 * clip_in
            x = f.read(n_read, dtype="float32")
            assert len(x) == n_read, f"short read at clip {b0}: {len(x)} < {n_read}"
            n_full = n_read // clip_in
            tail = x[n_full * clip_in:]
            if len(tail):
                x = np.concatenate([x[:n_full * clip_in], _repeat_pad(tail, clip_in)])
            y = resample(torch.from_numpy(x).to(device).unsqueeze(0)).squeeze(0)
            y = y[: (b1 - b0) * clip_model].reshape(b1 - b0, clip_model)
            emb = encoder(y)[0]
            embeddings[b0:b1] = emb.float().cpu().numpy()
    return embeddings, total_in / sr_in


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=["ego4d", "egolife"])
    p.add_argument("--manifest", type=Path, default=None,
                   help="Override the dataset's default manifest path.")
    p.add_argument("--output-root", type=Path, required=True,
                   help="Dir to write <dataset>/scores.jsonl + meta.json under.")
    p.add_argument("--batch-size", type=int, default=128,
                   help="MSCLAP clips per encoder forward pass.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--model-fp", default=None,
                   help="Local CLAP_weights_2023.pth (default: HF hub download).")
    p.add_argument("--pool", default=BEST_POOL,
                   help=f"Pooling for dist_K_pool. Default: {BEST_POOL}")
    p.add_argument("--K", type=int, default=BEST_K,
                   help=f"Previous-neighbour window size. Default: {BEST_K}")
    p.add_argument("--max-videos", type=int, default=None,
                   help="Cap videos for smoke testing.")
    p.add_argument("--split", choices=["train", "val", "test"], default="test",
                   help="Ego4D split (eval-set filters applied). EgoLife has no splits.")
    p.add_argument("--save-embeddings", action="store_true",
                   help="Also write each video's per-clip embeddings to "
                        "<output-root>/<dataset>/embeddings/<uid>.npy (for K / pooling sweeps).")
    p.add_argument("--force-rerun", action="store_true",
                   help="Rebuild scores.jsonl from scratch even if present. "
                        "Default: resume (skip uids whose line is already there).")
    args = p.parse_args()

    import torch
    import torchaudio.transforms as T
    from msclap import CLAP

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    clap = CLAP(model_fp=args.model_fp, version="2023", use_cuda=use_cuda)
    encoder = clap.clap.audio_encoder.eval()
    sr_model = clap.args.sampling_rate  # 44100
    clip_s = clap.args.duration           # 7
    sr_in = 16000                         # dataset FLACs
    resample = T.Resample(sr_in, sr_model).to(device)

    out_dir = args.output_root / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "scores.jsonl"
    meta_path = out_dir / "meta.json"

    # ---- resume: scan existing scores.jsonl for completed uids ----------
    done: set[str] = set()
    if scores_path.exists() and not args.force_rerun:
        with scores_path.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["uid"])
                except Exception:
                    pass
        print(f"[msclap-score] resume: {len(done)} uids already in {scores_path}", flush=True)

    if args.dataset == "egolife" and args.split != "test":
        p.error("--split applies to ego4d only")
    videos = _load_videos(args.dataset, args.manifest, args.split)
    todo = [v for v in videos if v["uid"] not in done]
    if args.max_videos:
        todo = todo[: args.max_videos]
    print(f"[msclap-score] dataset={args.dataset} total={len(videos)} already_done={len(done)} to_process={len(todo)}", flush=True)

    meta = {
        "dataset": args.dataset,
        "pool": args.pool,
        "K": args.K,
        "stride_s": clip_s,
        "model": "msclap-2023",
        "model_sample_rate": sr_model,
        "input_sample_rate": sr_in,
        "git_sha": _git_sha(),
        "l2_normalized": False,
        # Clip k covers manifest time [k*stride_s, (k+1)*stride_s): encoding
        # starts at audio_offset_s and stops at the manifest duration.
        "grid": "manifest",
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    mode = "a" if (scores_path.exists() and not args.force_rerun) else "w"
    t0 = time.time()
    with scores_path.open(mode) as out:
        for i, v in enumerate(todo, 1):
            uid = v["uid"]
            audio_path = Path(v["audio_path"])
            if not audio_path.exists():
                print(f"  ({i}/{len(todo)}) {uid} SKIP: audio missing", flush=True)
                continue
            tv = time.time()
            emb, dur_s = _encode_video(
                audio_path, encoder=encoder, resample=resample, device=device,
                sr_in=sr_in, sr_model=sr_model, clip_s=clip_s, batch_size=args.batch_size,
                audio_offset_s=float(v.get("audio_offset_s", 0.0)),
                duration_s=float(v["duration"]),
            )
            if args.save_embeddings:
                emb_dir = out_dir / "embeddings"
                emb_dir.mkdir(exist_ok=True)
                np.save(emb_dir / f"{uid}.npy", emb.astype(np.float32))
            dist = pooled_boundary_distance(emb, K=args.K, pool=args.pool)
            # Round for compact JSONL; 5 decimals is well below MSCLAP's precision
            dist_list = [round(float(x), 5) for x in dist]
            out.write(json.dumps({
                "uid": uid, "duration_s": round(dur_s, 3), "n_clips": int(emb.shape[0]),
                "dist": dist_list,
            }) + "\n")
            out.flush()
            el = time.time() - tv
            print(f"  ({i}/{len(todo)}) {uid} DONE n_clips={emb.shape[0]} dur={dur_s:.0f}s wall={el:.1f}s", flush=True)

    print(f"[msclap-score] all done wall={time.time()-t0:.0f}s  {scores_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
