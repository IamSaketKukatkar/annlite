"""Distance functions.

Every index minimises one number per (query, vector) pair, here called the
*distance*, where smaller always means more similar:

========  ==========================================  =====================
metric    distance returned                           range
========  ==========================================  =====================
l2        squared Euclidean distance                  0 and up
cosine    1 - cosine similarity                       0 to 2
ip        minus the inner product                     any real number
========  ==========================================  =====================

Squared L2 is used because it ranks vectors exactly like L2 and saves a square
root per pair. For cosine, vectors are scaled to unit length once when they are
added, after which cosine similarity is a plain dot product.
"""

from __future__ import annotations

import numpy as np

from annlite.errors import UsageError

METRICS = ("l2", "cosine", "ip")


def check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise UsageError(f"metric must be one of {', '.join(METRICS)}, not {metric!r}")
    return metric


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """Scale each row to unit length. All-zero rows are left as zeros."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float32))
    norms[norms == 0.0] = 1.0
    return (x / norms[:, None]).astype(np.float32, copy=False)


def prepare(metric: str, x: np.ndarray) -> np.ndarray:
    """What an index stores for ``x``: unit vectors for cosine, ``x`` otherwise."""
    if metric == "cosine":
        return normalize_rows(x)
    return np.ascontiguousarray(x, dtype=np.float32)


def exact(metric: str, q: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Distance from one prepared query to each prepared row, computed the careful way.

    For L2 this subtracts first and squares second. The shortcut
    ``|x|^2 - 2 x.q + |q|^2`` is faster in bulk but loses digits when the two
    vectors are close, so the indexes use the shortcut only to shortlist and
    this function for the distances they hand back.
    """
    if metric == "l2":
        diff = rows - q
        return np.einsum("ij,ij->i", diff, diff)
    dots = rows @ q
    if metric == "cosine":
        return (1.0 - dots).astype(np.float32, copy=False)
    return -dots


def pairwise(metric: str, rows: np.ndarray) -> np.ndarray:
    """All distances between prepared rows, as a square matrix."""
    gram = rows @ rows.T
    if metric == "l2":
        sq = np.einsum("ij,ij->i", rows, rows)
        out = sq[:, None] + sq[None, :] - 2.0 * gram
        np.maximum(out, 0.0, out=out)
        return out
    if metric == "cosine":
        return 1.0 - gram
    return -gram


def squared_norms(rows: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", rows, rows).astype(np.float32, copy=False)
