"""Shared fixtures. All vector data here is real SIFT data (see tests/data/README.md)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from annlite import FlatIndex, HNSWIndex, IVFFlatIndex, IVFPQIndex, vecio

DATA = os.path.join(os.path.dirname(__file__), "data")
BASE_FILE = os.path.join(DATA, "siftsmall_base.bvecs")
QUERY_FILE = os.path.join(DATA, "siftsmall_query.fvecs")
GT_FILE = os.path.join(DATA, "siftsmall_groundtruth.ivecs")
SMALL = 2000
NLIST = 32


@pytest.fixture(scope="session")
def sift_base() -> np.ndarray:
    return vecio.read_vectors(BASE_FILE)


@pytest.fixture(scope="session")
def sift_queries() -> np.ndarray:
    return vecio.read_vectors(QUERY_FILE)


@pytest.fixture(scope="session")
def sift_gt() -> np.ndarray:
    return vecio.read_array(GT_FILE)


@pytest.fixture(scope="session")
def small(sift_base: np.ndarray) -> np.ndarray:
    """The first 2,000 base vectors: enough structure, quick to index."""
    return sift_base[:SMALL].copy()


def make_index(kind: str, base: np.ndarray, metric: str = "l2", ids=None):
    dim = base.shape[1]
    if kind == "flat":
        index = FlatIndex(dim, metric)
    elif kind == "hnsw":
        index = HNSWIndex(dim, metric, M=12, ef_construction=80, seed=1)
    elif kind == "ivf":
        index = IVFFlatIndex(dim, metric, nlist=NLIST, seed=1)
    else:
        index = IVFPQIndex(dim, metric, nlist=NLIST, pq_m=16, seed=1, store_vectors=True)
    if hasattr(index, "train"):
        index.train(base, iters=8)
    if len(base):
        index.add(base, ids=ids)
    return index


def full(kind: str) -> dict:
    """Search options under which flat and ivf are exact and the others are near it."""
    return {
        "flat": {},
        "hnsw": {"ef": 200},
        "ivf": {"nprobe": NLIST},
        "ivfpq": {"nprobe": NLIST, "rerank": 10},
    }[kind]


KINDS = ("flat", "hnsw", "ivf", "ivfpq")


@pytest.fixture(scope="session")
def built(small: np.ndarray) -> dict:
    """One index of every type over the 2,000-vector set. Treat as read-only."""
    return {kind: make_index(kind, small) for kind in KINDS}


def brute(base: np.ndarray, q: np.ndarray, k: int, metric: str = "l2"):
    """Independent reference: float64 NumPy, no shared code with the package."""
    b = base.astype(np.float64)
    q = q.astype(np.float64)
    if metric == "cosine":
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-300)
        q = q / max(np.linalg.norm(q), 1e-300)
        d = 1.0 - b @ q
    elif metric == "ip":
        d = -(b @ q)
    else:
        d = ((b - q) ** 2).sum(axis=1)
    order = np.lexsort((np.arange(len(d)), d))[:k]
    return order, d[order]
