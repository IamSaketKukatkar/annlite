"""IVF: the inverted-file index, and its exact-vector form IVF-Flat.

The idea. Run k-means once to pick ``nlist`` centres ("centroids"). Each
centroid owns a cell: the region of space closer to it than to any other
centroid. Every vector is filed in the list of the cell it falls in. A query
looks only inside the ``nprobe`` cells whose centroids are nearest to it, so
it compares against roughly ``nprobe / nlist`` of the data.

It misses a true neighbour exactly when that neighbour sits in a cell that was
not probed, which happens near cell borders. Raising ``nprobe`` trades speed
for recall, and ``nprobe = nlist`` is plain exact search.

``_IVFBase`` holds what IVF-Flat and IVF-PQ share: training the centroids,
assigning vectors to cells, the per-cell lists and picking cells to probe.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from annlite import bugs
from annlite.distance import exact, squared_norms
from annlite.errors import CorruptIndexError, UsageError
from annlite.flat import shortlist, shortlist_scores
from annlite.index import BaseIndex, Progress, _grow, _section, as_vectors, prepare, top_k
from annlite.index import register as register_index
from annlite.kmeans import assign, kmeans

_ADD_BLOCK = 100_000


class InvertedLists:
    """``nlist`` growable lists; every list holds the same named columns."""

    def __init__(self, nlist: int, columns: dict[str, tuple[Any, int]]) -> None:
        self.nlist = nlist
        self.columns = columns  # name -> (dtype, width); width 0 means a 1-D column
        self.sizes = np.zeros(nlist, dtype=np.int64)
        self.data: dict[str, list[np.ndarray]] = {
            name: [self._empty(dtype, width, 0) for _ in range(nlist)]
            for name, (dtype, width) in columns.items()
        }

    @staticmethod
    def _empty(dtype: Any, width: int, rows: int) -> np.ndarray:
        return np.empty((rows, width) if width else (rows,), dtype=dtype)

    def append(self, labels: np.ndarray, **cols: np.ndarray) -> None:
        """File row ``i`` of every column under list ``labels[i]``."""
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        cells, starts = np.unique(sorted_labels, return_index=True)
        ends = np.append(starts[1:], labels.shape[0])
        for cell, a, b in zip(cells.tolist(), starts.tolist(), ends.tolist(), strict=True):
            rows = order[a:b]
            old = int(self.sizes[cell])
            for name, values in cols.items():
                arr = self.data[name][cell]
                if arr.shape[0] < old + (b - a):
                    grown = _grow(arr[:old], old + (b - a))
                    arr = self.data[name][cell] = grown
                arr[old : old + (b - a)] = values[rows]
            self.sizes[cell] = old + (b - a)

    def get(self, name: str, cell: int) -> np.ndarray:
        return self.data[name][cell][: self.sizes[cell]]

    def concat(self, name: str) -> np.ndarray:
        dtype, width = self.columns[name]
        parts = [self.get(name, c) for c in range(self.nlist) if self.sizes[c]]
        return np.concatenate(parts) if parts else self._empty(dtype, width, 0)

    def load(self, sizes: np.ndarray, **cols: np.ndarray) -> None:
        """Split big concatenated columns back into per-list views."""
        self.sizes = sizes.astype(np.int64)
        bounds = np.concatenate(([0], np.cumsum(self.sizes)))
        for name, big in cols.items():
            self.data[name] = [big[bounds[c] : bounds[c + 1]] for c in range(self.nlist)]

    def keep(self, alive: np.ndarray, renumber: np.ndarray) -> InvertedLists:
        """A copy without the rows whose slot is dead; slots renumbered."""
        fresh = InvertedLists(self.nlist, self.columns)
        for cell in range(self.nlist):
            slots = self.get("slots", cell)
            good = alive[slots]
            for name in self.columns:
                col = self.get(name, cell)[good]
                fresh.data[name][cell] = renumber[col].astype(np.int32) if name == "slots" else col
            fresh.sizes[cell] = int(good.sum())
        return fresh


class _IVFBase(BaseIndex):
    def __init__(self, dim: int, metric: str, nlist: int, seed: int) -> None:
        super().__init__(dim, metric)
        for name, value, lo, hi in (("nlist", nlist, 1, 1 << 20), ("seed", seed, 0, 2**63 - 1)):
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise UsageError(f"{name} must be a whole number from {lo} to {hi}, not {value!r}")
        self.nlist = nlist
        self.seed = seed
        self._centroids: np.ndarray | None = None
        self._c_sq: np.ndarray | None = None
        self._assign = np.empty(0, dtype=np.int32)  # slot -> cell
        self._lists: InvertedLists = self._new_lists()

    def _new_lists(self) -> InvertedLists:
        raise NotImplementedError

    # --------------------------------------------------------------- training

    @property
    def trained(self) -> bool:
        return self._centroids is not None

    def train(self, sample: Any, iters: int = 20) -> None:
        """Learn the centroids (and for IVF-PQ the codebooks) from sample vectors."""
        if self._n:
            raise UsageError("train() must be called before any vectors are added")
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
            raise UsageError("iters must be a whole number of at least 1")
        x = prepare(self.metric, as_vectors(sample, self.dim, "training vectors"))
        if x.shape[0] < self.nlist:
            raise UsageError(
                f"nlist={self.nlist} needs at least {self.nlist} training vectors, got {x.shape[0]}"
            )
        t0 = time.perf_counter()
        self._set_centroids(kmeans(x, self.nlist, iters=iters, seed=self.seed))
        self._train_more(x, iters)
        self.build_seconds += time.perf_counter() - t0

    def _train_more(self, x: np.ndarray, iters: int) -> None:
        """IVF-PQ trains its codebooks here."""

    def _set_centroids(self, centroids: np.ndarray) -> None:
        self._centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self._c_sq = squared_norms(self._centroids)

    def _require_ready_for_add(self) -> None:
        if not self.trained:
            raise UsageError(f"{self.kind} index must be trained before vectors are added")

    # -------------------------------------------------------------------- add

    def _cells_for(self, vecs: np.ndarray) -> np.ndarray:
        """Cell of each vector: the nearest centroid by squared L2."""
        if bugs.on("ivf_wrong_cell") and self.nlist > 1:
            c_sq = self._c_sq[None, :]
            scores = c_sq - 2.0 * (vecs @ self._centroids.T)
            return np.argsort(scores, axis=1)[:, 1].astype(np.int32)
        return assign(vecs, self._centroids)

    def _add_slots(self, start: int, vecs: np.ndarray, progress: Progress) -> None:
        n = vecs.shape[0]
        self._assign = _grow(self._assign, start + n)
        self._add_extra(start, vecs)
        for a in range(0, n, _ADD_BLOCK):
            block = vecs[a : a + _ADD_BLOCK]
            cells = self._cells_for(block)
            slots = np.arange(start + a, start + a + block.shape[0], dtype=np.int32)
            self._assign[slots] = cells
            self._lists.append(cells, slots=slots, **self._payload(block, cells))
            if progress:
                progress(min(a + _ADD_BLOCK, n), n)

    def _add_extra(self, start: int, vecs: np.ndarray) -> None:
        """IVF-PQ optionally keeps raw vectors here."""

    def _payload(self, vecs: np.ndarray, cells: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    # ----------------------------------------------------------------- search

    def _search_params(self, k: int, params: dict[str, Any]) -> dict[str, Any]:
        nprobe = params.pop("nprobe", None)
        if nprobe is None:
            nprobe = max(1, self.nlist // 16)
        if isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or nprobe < 1:
            raise UsageError("nprobe must be a whole number of at least 1")
        opts = self._more_search_params(k, params)
        if params:
            raise UsageError(f"{self.kind} search does not take the option {sorted(params)[0]!r}")
        opts["nprobe"] = min(int(nprobe), self.nlist)
        return opts

    def _more_search_params(self, k: int, params: dict[str, Any]) -> dict[str, Any]:
        return {}

    def _probe(self, q: np.ndarray, nprobe: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``nprobe`` cells to scan, nearest centroid first, and their scores."""
        dots = self._centroids @ q
        scores = -dots if self.metric == "ip" else self._c_sq - 2.0 * dots
        if nprobe < self.nlist:
            near = np.argpartition(scores, nprobe - 1)[:nprobe]
        else:
            near = np.arange(self.nlist)
        near = near[np.argsort(scores[near], kind="stable")]
        if bugs.on("ivf_probe_off_by_one") and near.shape[0] > 1:
            near = near[1:]
        return near, scores[near]

    # ------------------------------------------------------------ persistence

    def _base_sections(self) -> dict[str, np.ndarray]:
        return {
            "centroids": self._centroids
            if self.trained
            else np.empty((0, self.dim), dtype=np.float32),
            "assign": self._assign[: self._n],
            "list_sizes": self._lists.sizes,
            "list_slots": self._lists.concat("slots"),
        }

    def _restore_base(self, sections: dict[str, np.ndarray]) -> np.ndarray:
        n = self._n
        cent = sections.get("centroids")
        if cent is None or cent.ndim != 2 or cent.shape[0] not in (0, self.nlist):
            raise CorruptIndexError("centroid table has the wrong shape")
        if cent.shape[0]:
            self._set_centroids(_section(sections, "centroids", (self.nlist, self.dim), np.float32))
        elif n:
            raise CorruptIndexError("index holds vectors but no centroids")
        self._assign = _section(sections, "assign", (n,), np.int32)
        sizes = _section(sections, "list_sizes", (self.nlist,), np.int64)
        if (sizes < 0).any() or int(sizes.sum()) != n:
            raise CorruptIndexError("inverted list sizes do not add up to the vector count")
        _section(sections, "list_slots", (n,), np.int32)
        return sizes

    def _check_lists(self, deep: bool) -> tuple[list[str], dict[str, Any]]:
        """Invariants shared by both IVF types."""
        n = self._n
        errors: list[str] = []
        sizes = self._lists.sizes
        stats: dict[str, Any] = {
            "vectors": n,
            "deleted": self._n_deleted,
            "nlist": self.nlist,
            "trained": self.trained,
        }
        if not self.trained:
            if n:
                errors.append("index holds vectors but was never trained")
            return errors, stats
        if not np.isfinite(self._centroids).all():
            errors.append("a centroid contains NaN or infinity")
            return errors, stats
        if int(sizes.sum()) != n:
            errors.append(f"lists hold {int(sizes.sum())} entries but the index has {n} slots")
            return errors, stats
        slots = self._lists.concat("slots").astype(np.int64)
        if n and (int(slots.min()) < 0 or int(slots.max()) >= n):
            errors.append("an inverted list points at a slot that does not exist")
            return errors, stats
        if np.bincount(slots, minlength=n).max(initial=1) != 1 or np.unique(slots).shape[0] != n:
            errors.append("a slot is filed in more than one list or missing from all lists")
            return errors, stats
        cell_of_row = np.repeat(np.arange(self.nlist), sizes)
        if not np.array_equal(self._assign[:n][slots], cell_of_row):
            errors.append("the slot-to-cell table disagrees with the inverted lists")
        stats["empty_lists"] = int((sizes == 0).sum())
        stats["largest_list"] = int(sizes.max()) if self.nlist else 0
        stats["mean_list"] = round(n / self.nlist, 1)
        return errors, stats


@register_index
class IVFFlatIndex(_IVFBase):
    """IVF with the original vectors stored inside each cell."""

    kind = "ivf"

    def __init__(self, dim: int, metric: str = "l2", *, nlist: int = 100, seed: int = 0) -> None:
        super().__init__(dim, metric, nlist, seed)

    def _new_lists(self) -> InvertedLists:
        cols: dict[str, tuple[Any, int]] = {"slots": (np.int32, 0), "vecs": (np.float32, self.dim)}
        if self.metric == "l2":
            cols["norms"] = (np.float32, 0)
        return InvertedLists(self.nlist, cols)

    def _payload(self, vecs: np.ndarray, cells: np.ndarray) -> dict[str, np.ndarray]:
        out = {"vecs": vecs}
        if self.metric == "l2":
            out["norms"] = squared_norms(vecs)
        return out

    def _search_one(
        self, q: np.ndarray, k: int, ok: np.ndarray | None, opts: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        cells, _ = self._probe(q, opts["nprobe"])
        lists = self._lists
        metric = self.metric
        parts: list[np.ndarray] = []
        used: list[int] = []
        for cell in cells.tolist():
            if not lists.sizes[cell]:
                continue
            norms = lists.get("norms", cell) if metric == "l2" else None
            scores = shortlist_scores(metric, q, lists.get("vecs", cell), norms)
            if ok is not None:
                scores[~ok[lists.get("slots", cell)]] = np.inf
            parts.append(scores)
            used.append(cell)
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        scores = np.concatenate(parts)
        short = shortlist(scores, k)
        short = short[np.isfinite(scores[short])]
        if short.shape[0] == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        # Translate positions in the concatenated scores back to (cell, row).
        bounds = np.cumsum([p.shape[0] for p in parts])
        which = np.searchsorted(bounds, short, side="right")
        rows = short - np.concatenate(([0], bounds[:-1]))[which]
        vecs = np.empty((short.shape[0], self.dim), dtype=np.float32)
        slots = np.empty(short.shape[0], dtype=np.int64)
        for i, (w, r) in enumerate(zip(which.tolist(), rows.tolist(), strict=True)):
            vecs[i] = lists.data["vecs"][used[w]][r]
            slots[i] = lists.data["slots"][used[w]][r]
        return top_k(slots, exact(metric, q, vecs), k)

    def _vector_at(self, slot: int) -> np.ndarray:
        cell = int(self._assign[slot])
        row = int(np.flatnonzero(self._lists.get("slots", cell) == slot)[0])
        return self._lists.get("vecs", cell)[row].copy()

    def _params(self) -> dict[str, Any]:
        return {"nlist": self.nlist, "seed": self.seed}

    def _sections(self) -> dict[str, np.ndarray]:
        out = self._base_sections()
        out["list_vectors"] = self._lists.concat("vecs")
        return out

    @classmethod
    def _blank(cls, meta: dict[str, Any]) -> IVFFlatIndex:
        p = meta["params"]
        return cls(meta["dim"], meta["metric"], nlist=p["nlist"], seed=p["seed"])

    def _restore(self, sections: dict[str, np.ndarray]) -> None:
        sizes = self._restore_base(sections)
        vecs = _section(sections, "list_vectors", (self._n, self.dim), np.float32)
        cols = {"slots": sections["list_slots"], "vecs": vecs}
        if self.metric == "l2":
            cols["norms"] = squared_norms(vecs)
        self._lists.load(sizes, **cols)

    def memory(self) -> dict[str, int]:
        out = super().memory()
        if self.metric == "l2":
            out["norms (rebuilt on load)"] = self._n * 4
        return out

    def check(self, deep: bool = True) -> dict[str, Any]:
        errors, stats = self._check_lists(deep)
        if deep and not errors and self._n:
            vecs = self._lists.concat("vecs")
            if not np.isfinite(vecs).all():
                errors.append("stored vectors contain NaN or infinity")
            else:
                errors += misfiled(self, vecs)
        return {"errors": errors, "stats": stats}

    def compact(self) -> IVFFlatIndex:
        fresh = IVFFlatIndex(self.dim, self.metric, nlist=self.nlist, seed=self.seed)
        _compact_into(self, fresh)
        return fresh


def misfiled(index: _IVFBase, vecs: np.ndarray) -> list[str]:
    """Check that every vector sits in the cell of its nearest centroid.

    ``vecs`` are the vectors in list order. A tiny tolerance absorbs
    floating-point ties between two almost equally near centroids.
    """
    cell_of_row = np.repeat(np.arange(index.nlist), index._lists.sizes)
    step = max(1, (1 << 24) // max(1, index.nlist))
    for start in range(0, vecs.shape[0], step):
        block = vecs[start : start + step]
        scores = index._c_sq[None, :] - 2.0 * (block @ index._centroids.T)
        mine = scores[np.arange(block.shape[0]), cell_of_row[start : start + step]]
        best = scores.min(axis=1)
        slack = 1e-4 * (np.abs(best) + np.einsum("ij,ij->i", block, block) + 1.0)
        bad = np.flatnonzero(mine > best + slack)
        if bad.shape[0]:
            return [
                f"{bad.shape[0]} vectors in rows {start}..{start + block.shape[0] - 1} are "
                "not filed under their nearest centroid"
            ]
    return []


def _compact_into(old: _IVFBase, fresh: _IVFBase) -> None:
    """Copy the trained state and the live rows of ``old`` into ``fresh``."""
    n = old._n
    alive = ~old._deleted[:n]
    renumber = np.cumsum(alive) - 1
    if old.trained:
        fresh._set_centroids(old._centroids.copy())
    fresh._lists = old._lists.keep(alive, renumber)
    fresh._assign = old._assign[:n][alive].copy()
    fresh._ids = old._ids[:n][alive].copy()
    fresh._n = int(alive.sum())
    fresh._deleted = np.zeros(fresh._n, dtype=bool)
    fresh._sequential = bool(np.array_equal(fresh._ids, np.arange(fresh._n, dtype=np.int64)))
    fresh._next_id = old._next_id
    fresh.build_seconds = old.build_seconds
