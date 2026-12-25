"""Exact brute-force search: compare the query with every vector.

This is the ground truth the approximate indexes are measured against, and it
is also the honest baseline: for a few thousand vectors nothing beats it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from annlite.distance import check_metric, exact, prepare, squared_norms
from annlite.errors import UsageError
from annlite.index import BaseIndex, Progress, _grow, _section, as_vectors, register, top_k

# Extra candidates kept from the fast pass before the careful re-check.
_SHORTLIST_PAD = 16


def shortlist_scores(
    metric: str, q: np.ndarray, rows: np.ndarray, norms: np.ndarray | None
) -> np.ndarray:
    """Fast ranking scores of ``q`` against ``rows`` (one matrix-vector product).

    For L2 the constant ``|q|^2`` is left out because it does not change the
    order. The scores are only used to pick a shortlist.
    """
    dots = rows @ q
    if metric == "l2":
        return norms - 2.0 * dots
    return -dots


def shortlist(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the best ``k`` scores plus a safety margin, in ascending position.

    Everything tied with the last shortlisted score is included too, so that a
    run of equal distances is always resolved the same way (lowest id first)
    by the exact pass that follows.
    """
    want = k + _SHORTLIST_PAD
    if want >= scores.shape[0]:
        return np.arange(scores.shape[0])
    kth = np.partition(scores, want - 1)[want - 1]
    return np.flatnonzero(scores <= kth)


@register
class FlatIndex(BaseIndex):
    kind = "flat"

    def __init__(self, dim: int, metric: str = "l2") -> None:
        super().__init__(dim, metric)
        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._norms = np.empty(0, dtype=np.float32)

    def _add_slots(self, start: int, vecs: np.ndarray, progress: Progress) -> None:
        end = start + vecs.shape[0]
        self._vecs = _grow(self._vecs, end)
        self._vecs[start:end] = vecs
        if self.metric == "l2":
            self._norms = _grow(self._norms, end)
            self._norms[start:end] = squared_norms(vecs)
        if progress:
            progress(vecs.shape[0], vecs.shape[0])

    def _search_one(
        self, q: np.ndarray, k: int, ok: np.ndarray | None, opts: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        n = self._n
        if ok is None:
            slots = None
            rows = self._vecs[:n]
            norms = self._norms[:n] if self.metric == "l2" else None
        else:
            slots = np.flatnonzero(ok)
            rows = self._vecs[slots]
            norms = self._norms[slots] if self.metric == "l2" else None
        scores = shortlist_scores(self.metric, q, rows, norms)
        short = shortlist(scores, k)
        dists = exact(self.metric, q, rows[short])
        if slots is not None:
            short = slots[short]
        return top_k(short, dists, k)

    def _vector_at(self, slot: int) -> np.ndarray:
        return self._vecs[slot].copy()

    def _sections(self) -> dict[str, np.ndarray]:
        return {"vectors": self._vecs[: self._n]}

    @classmethod
    def _blank(cls, meta: dict[str, Any]) -> FlatIndex:
        return cls(meta["dim"], meta["metric"])

    def _restore(self, sections: dict[str, np.ndarray]) -> None:
        self._vecs = _section(sections, "vectors", (self._n, self.dim), np.float32)
        if self.metric == "l2":
            self._norms = squared_norms(self._vecs)

    def memory(self) -> dict[str, int]:
        out = super().memory()
        if self.metric == "l2":
            out["norms (rebuilt on load)"] = self._n * 4
        return out

    def check(self, deep: bool = True) -> dict[str, Any]:
        errors: list[str] = []
        if deep and not np.isfinite(self._vecs[: self._n]).all():
            errors.append("stored vectors contain NaN or infinity")
        return {"errors": errors, "stats": {"vectors": self._n, "deleted": self._n_deleted}}

    def compact(self) -> FlatIndex:
        fresh = FlatIndex(self.dim, self.metric)
        live = ~self._deleted[: self._n]
        if live.any():
            # Stored vectors are already prepared; bypass a second normalisation.
            fresh._adopt(self._vecs[: self._n][live], self._ids[: self._n][live])
        fresh._next_id = max(fresh._next_id, self._next_id)
        return fresh


def exact_knn(
    base: np.ndarray, queries: np.ndarray, k: int, metric: str = "l2", progress: Progress = None
) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth: row numbers and distances of the true ``k`` nearest base rows.

    Works on blocks of queries so that the score matrix is one big matrix
    product, then re-computes the distances of a shortlist the careful way.
    Ties are broken by row number, exactly like ``FlatIndex.search``.
    """
    check_metric(metric)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise UsageError("k must be a whole number of at least 1")
    base = prepare(metric, as_vectors(base, np.shape(base)[-1], "base vectors"))
    queries = prepare(metric, as_vectors(queries, base.shape[1], "queries"))
    n, nq = base.shape[0], queries.shape[0]
    norms = squared_norms(base) if metric == "l2" else None
    ids = np.full((nq, k), -1, dtype=np.int64)
    dists = np.full((nq, k), np.inf, dtype=np.float32)
    block = max(1, (1 << 25) // max(1, n))
    for start in range(0, nq, block):
        qb = queries[start : start + block]
        scores = -(qb @ base.T)
        if norms is not None:
            scores *= 2.0
            scores += norms[None, :]
        for i in range(qb.shape[0]):
            short = shortlist(scores[i], k)
            rows, d = top_k(short, exact(metric, qb[i], base[short]), k)
            ids[start + i, : rows.shape[0]] = rows
            dists[start + i, : rows.shape[0]] = d
        if progress:
            progress(min(start + block, nq), nq)
    return ids, dists
