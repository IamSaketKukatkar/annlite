"""Lloyd's k-means, the clustering step behind IVF cells and PQ codebooks.

Repeat two steps: (1) give every point to its nearest centre, (2) move every
centre to the mean of its points. Distances use the expansion
``|x - c|^2 = |x|^2 - 2 x.c + |c|^2`` so that step 1 is one matrix product.

An empty cluster (no point chose it) is refilled the way FAISS does it: take
the currently largest cluster and split it by nudging two copies of its centre
in opposite directions.
"""

from __future__ import annotations

import numpy as np

from annlite import bugs
from annlite.errors import UsageError

_BLOCK = 1 << 24  # entries of the points-by-centres matrix handled per block


def assign(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid (squared L2) for every row of ``x``."""
    out = np.empty(x.shape[0], dtype=np.int32)
    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    step = max(1, _BLOCK // max(1, centroids.shape[0]))
    for start in range(0, x.shape[0], step):
        block = x[start : start + step]
        scores = c_sq[None, :] - 2.0 * (block @ centroids.T)
        out[start : start + step] = scores.argmin(axis=1)
    return out


def _means(x: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums and counts, via one sort instead of a Python loop."""
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, x.shape[1]), dtype=np.float64)
    filled = np.flatnonzero(counts)
    starts = np.concatenate(([0], np.cumsum(counts[filled])[:-1]))
    sums[filled] = np.add.reduceat(x[order].astype(np.float64), starts, axis=0)
    return sums, counts


def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Cluster the rows of ``x`` into ``k`` centroids. Returns a float32 ``(k, d)`` array."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.shape[0]
    if k < 1:
        raise UsageError("k-means needs at least one cluster")
    if n < k:
        raise UsageError(f"cannot train {k} clusters from only {n} vectors")
    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(max(1, iters)):
        labels = assign(x, centroids)
        sums, counts = _means(x, labels, k)
        if bugs.on("kmeans_empty_cells"):
            with np.errstate(invalid="ignore", divide="ignore"):
                centroids = (sums / counts[:, None]).astype(np.float32)
            continue
        filled = counts > 0
        centroids[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)
        for empty in np.flatnonzero(~filled):
            big = int(counts.argmax())
            nudge = 1.0 / 1024.0
            centroids[empty] = centroids[big] * (1.0 + nudge)
            centroids[big] = centroids[big] * (1.0 - nudge)
            # Pretend the big cluster was shared so the next empty one picks another.
            counts[empty] = counts[big] // 2
            counts[big] -= counts[empty]
    return centroids
