"""IVF-PQ: inverted lists whose entries are product-quantized residuals.

This is the IVFADC index of Jegou, Douze and Schmid (2011). Two ideas stacked:

* IVF narrows the search to a few cells (see :mod:`annlite.ivf`).
* Inside a cell each vector is stored not as 4 bytes per dimension but as
  ``m`` one-byte codes (see :mod:`annlite.pq`). What gets encoded is the
  **residual** ``x - centroid``: the part of the vector the cell's centroid
  does not already explain. The paper's argument is that residuals are
  smaller than the vectors, so the same codebooks describe them more
  precisely. Measured on SIFT1M (``scripts/pq_residual.py``) the gain is
  modest and only appears with many cells: with 16 cells residual codes are
  *worse* than raw ones, with 1,000 cells about 2 % better.

The price is that distances are approximate. If ``store_vectors`` is on, the
index also keeps the raw vectors and ``rerank=r`` re-scores the best ``r * k``
candidates exactly. That buys back most of the recall and gives back all of the memory saving.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from annlite.distance import exact
from annlite.errors import CorruptIndexError, UsageError
from annlite.index import _grow, _section, register, top_k
from annlite.ivf import InvertedLists, _compact_into, _IVFBase, misfiled
from annlite.pq import ProductQuantizer

_PQ_TRAIN_CAP = 65536


@register
class IVFPQIndex(_IVFBase):
    kind = "ivfpq"

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        *,
        nlist: int = 100,
        pq_m: int = 8,
        pq_bits: int = 8,
        store_vectors: bool = False,
        seed: int = 0,
    ) -> None:
        self.pq = ProductQuantizer(dim, pq_m, pq_bits)
        self.store_vectors = bool(store_vectors)
        super().__init__(dim, metric, nlist, seed)
        self._raw = np.empty((0, self.dim), dtype=np.float32)

    def _new_lists(self) -> InvertedLists:
        return InvertedLists(self.nlist, {"slots": (np.int32, 0), "codes": (np.uint8, self.pq.m)})

    @property
    def trained(self) -> bool:
        return self._centroids is not None and self.pq.trained

    def _train_more(self, x: np.ndarray, iters: int) -> None:
        if x.shape[0] > _PQ_TRAIN_CAP:
            rng = np.random.default_rng(self.seed + 1)
            x = x[np.sort(rng.choice(x.shape[0], size=_PQ_TRAIN_CAP, replace=False))]
        residuals = x - self._centroids[self._cells_for(x)]
        try:
            self.pq.train(residuals, iters=iters, seed=self.seed + 2)
        except UsageError:
            self._centroids = None
            raise

    def _add_extra(self, start: int, vecs: np.ndarray) -> None:
        if self.store_vectors:
            self._raw = _grow(self._raw, start + vecs.shape[0])
            self._raw[start : start + vecs.shape[0]] = vecs

    def _payload(self, vecs: np.ndarray, cells: np.ndarray) -> dict[str, np.ndarray]:
        return {"codes": self.pq.encode(vecs - self._centroids[cells])}

    # ----------------------------------------------------------------- search

    def _more_search_params(self, k: int, params: dict[str, Any]) -> dict[str, Any]:
        rerank = params.pop("rerank", 0)
        if isinstance(rerank, bool) or not isinstance(rerank, (int, np.integer)) or rerank < 0:
            raise UsageError("rerank must be a whole number, 0 or more")
        if rerank and not self.store_vectors:
            raise UsageError(
                "rerank needs the raw vectors; build the index with store_vectors=True"
            )
        return {"rerank": int(rerank)}

    def _search_one(
        self, q: np.ndarray, k: int, ok: np.ndarray | None, opts: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        cells, cell_scores = self._probe(q, opts["nprobe"])
        lists, pq = self._lists, self.pq
        by_ip = self.metric == "ip"
        table = pq.table_ip(q) if by_ip else None
        d_parts: list[np.ndarray] = []
        s_parts: list[np.ndarray] = []
        for cell, base in zip(cells.tolist(), cell_scores.tolist(), strict=True):
            if not lists.sizes[cell]:
                continue
            codes = lists.get("codes", cell)
            if by_ip:
                # -q.x = -q.centroid - q.residual; one table serves every cell.
                d = pq.adc(table, codes) + base
            else:
                # |q - x|^2 = |(q - centroid) - residual|^2; the table depends on the cell.
                d = pq.adc(pq.table_l2(q - self._centroids[cell]), codes)
            slots = lists.get("slots", cell)
            if ok is not None:
                good = ok[slots]
                d, slots = d[good], slots[good]
            d_parts.append(d)
            s_parts.append(slots)
        if not d_parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        dists = np.concatenate(d_parts).astype(np.float32, copy=False)
        slots = np.concatenate(s_parts).astype(np.int64)
        if self.metric == "cosine":
            dists = dists * 0.5  # for unit vectors |a - b|^2 = 2 * (1 - cos)
        if opts["rerank"]:
            slots, _ = top_k(slots, dists, k * opts["rerank"])
            dists = exact(self.metric, q, self._raw[slots])
        return top_k(slots, dists, k)

    # ------------------------------------------------------------ persistence

    def reconstruct(self, slot: int) -> np.ndarray:
        """Centroid plus decoded residual: the vector as the index sees it."""
        cell = int(self._assign[slot])
        row = int(np.flatnonzero(self._lists.get("slots", cell) == slot)[0])
        code = self._lists.get("codes", cell)[row : row + 1]
        return self._centroids[cell] + self.pq.decode(code)[0]

    def _vector_at(self, slot: int) -> np.ndarray:
        return self._raw[slot].copy() if self.store_vectors else self.reconstruct(slot)

    def _params(self) -> dict[str, Any]:
        return {
            "nlist": self.nlist,
            "seed": self.seed,
            "pq_m": self.pq.m,
            "pq_bits": self.pq.bits,
            "store_vectors": self.store_vectors,
        }

    def _sections(self) -> dict[str, np.ndarray]:
        out = self._base_sections()
        out["codebooks"] = (
            self.pq.codebooks
            if self.pq.trained
            else np.empty((0, self.pq.ksub, self.pq.dsub), dtype=np.float32)
        )
        out["list_codes"] = self._lists.concat("codes")
        if self.store_vectors:
            out["raw_vectors"] = self._raw[: self._n]
        return out

    @classmethod
    def _blank(cls, meta: dict[str, Any]) -> IVFPQIndex:
        p = meta["params"]
        return cls(
            meta["dim"],
            meta["metric"],
            nlist=p["nlist"],
            pq_m=p["pq_m"],
            pq_bits=p["pq_bits"],
            store_vectors=bool(p["store_vectors"]),
            seed=p["seed"],
        )

    def _restore(self, sections: dict[str, np.ndarray]) -> None:
        sizes = self._restore_base(sections)
        pq = self.pq
        books = sections.get("codebooks")
        if books is None or books.ndim != 3 or books.shape[0] not in (0, pq.m):
            raise CorruptIndexError("codebook table has the wrong shape")
        if books.shape[0]:
            pq.set_codebooks(_section(sections, "codebooks", (pq.m, pq.ksub, pq.dsub), np.float32))
        elif self._n:
            raise CorruptIndexError("index holds vectors but no codebooks")
        codes = _section(sections, "list_codes", (self._n, pq.m), np.uint8)
        if codes.size and int(codes.max()) >= pq.ksub:
            raise CorruptIndexError("a PQ code is larger than the codebook")
        self._lists.load(sizes, slots=sections["list_slots"], codes=codes)
        if self.store_vectors:
            self._raw = _section(sections, "raw_vectors", (self._n, self.dim), np.float32)

    def check(self, deep: bool = True) -> dict[str, Any]:
        errors, stats = self._check_lists(deep)
        stats["pq_m"] = self.pq.m
        stats["pq_bits"] = self.pq.bits
        if self.pq.trained and not np.isfinite(self.pq.codebooks).all():
            errors.append("a PQ codebook contains NaN or infinity")
        if deep and not errors and self._n and self.store_vectors:
            raw = self._raw[: self._n]
            if not np.isfinite(raw).all():
                errors.append("stored vectors contain NaN or infinity")
            else:
                errors += misfiled(self, raw[self._lists.concat("slots")])
        return {"errors": errors, "stats": stats}

    def compact(self) -> IVFPQIndex:
        fresh = IVFPQIndex(
            self.dim,
            self.metric,
            nlist=self.nlist,
            pq_m=self.pq.m,
            pq_bits=self.pq.bits,
            store_vectors=self.store_vectors,
            seed=self.seed,
        )
        _compact_into(self, fresh)
        if self.pq.trained:
            fresh.pq.set_codebooks(self.pq.codebooks.copy())
        if self.store_vectors:
            fresh._raw = self._raw[: self._n][~self._deleted[: self._n]].copy()
        return fresh
