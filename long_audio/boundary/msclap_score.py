# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Shared pooled-distance scoring for MSCLAP boundary detection.

Ported from notebooks/msclap_boundary.ipynb cell 4. One function:

    pooled_boundary_distance(embeddings, K=BEST_K, pool=BEST_POOL)

Produces a per-candidate novelty score (one value between consecutive 7-s
MSCLAP windows), the same thing the notebook sweeps thresholds over to
locate event boundaries.

Defaults are the (pool, K) point that scored best bF1 on SINS in the
msclap_boundary notebook (avg pool over the previous K=45 neighbours).
"""

from __future__ import annotations

import numpy as np


BEST_POOL: str = "avg"
BEST_K: int = 45

_POOL_FN = {"avg": np.mean, "min": np.min, "max": np.max}


def _unit(emb: np.ndarray) -> np.ndarray:
    """L2-normalise rows to unit length. Promotes to float64 so cosine sums
    are deterministic across backends (bit-matches the notebook's einsum)."""
    e = emb.astype(np.float64, copy=False)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    n = np.where(n > 0, n, 1.0)
    return e / n


def _pool_dists(sims: np.ndarray, pool: str, alpha: float | None) -> float:
    """Scalar pooled distance from a vector of K cosine SIMILARITIES."""
    dists = 1.0 - sims
    if pool == "wavg":
        n = len(dists)
        if n == 1:
            return float(dists[0])
        i = np.arange(n)
        w = alpha * (1.0 - alpha) ** i  # type: ignore[operator]
        w = w[::-1]
        return float((w * dists).sum() / w.sum())
    return float(_POOL_FN[pool](dists))


def pooled_boundary_distance(
    embeddings: np.ndarray,
    *,
    K: int = BEST_K,
    pool: str = BEST_POOL,
    alpha: float | None = None,
) -> np.ndarray:
    """Per-candidate novelty score.

    For each candidate boundary between MSCLAP clip ``j`` and clip ``j+1``,
    compute the pooled cosine DISTANCE between clip ``j+1`` and the previous
    ``K`` clips. Returns an array of length ``len(embeddings) - 1``.

    Near the start of the stream (``j < K-1``) the pool is taken over
    however many prior clips exist (3 at ``j=2``, etc.) rather than
    dropping those early candidates — keeps the candidate-time axis
    unchanged across ``K``.

    Pools: ``avg|min|max`` are uniform over the window; ``wavg`` is
    exponential-decay weighted (``alpha`` required).

    L2-normalisation and float64 promotion are applied internally — pass
    the raw MSCLAP ``audio_encoder`` projection output (NOT pre-normalised).
    """
    unit = _unit(embeddings)
    n_cand = len(unit) - 1
    out = np.empty(n_cand, dtype=np.float64)
    for j in range(n_cand):
        lo = max(0, j - K + 1)
        sims = unit[lo : j + 1] @ unit[j + 1]
        out[j] = _pool_dists(sims, pool, alpha)
    return out
