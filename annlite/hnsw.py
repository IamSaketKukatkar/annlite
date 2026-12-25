"""HNSW: Hierarchical Navigable Small World graphs.

Implements the index from Malkov and Yashunin, "Efficient and robust
approximate nearest neighbor search using Hierarchical Navigable Small World
graphs" (arXiv:1603.09320). Function names below point at the algorithm
numbers in that paper.

The idea in three sentences. Every vector is a node in a graph and is linked
to a handful of its near neighbours. To search, start at some node and keep
hopping to whichever neighbour is closer to the query; this "greedy walk"
finds a good answer after looking at only a tiny part of the data. To make the
walk start in the right area, a few nodes also live on sparser upper layers
that act like motorways: search the top layer first, drop down, repeat.

Storage. Links are kept in flat integer arrays, not Python lists:

* layer 0: ``_links0[slot]`` is a row of up to ``M0 = 2 * M`` neighbour
  slots and ``_cnt0[slot]`` says how many are in use.
* layers 1 and up: only about one node in ``M`` reaches them. Such a node
  owns ``level`` consecutive rows of ``_up_links`` (each up to ``M`` wide)
  starting at ``_up_off[slot]``; row ``_up_off[slot] + l - 1`` is layer ``l``.
"""

from __future__ import annotations

import math
import random
from heapq import heappop, heappush, heapreplace
from typing import Any

import numpy as np
from numpy import einsum

from annlite import bugs
from annlite.distance import exact, pairwise
from annlite.errors import CorruptIndexError, UsageError
from annlite.index import BaseIndex, Progress, _grow, _section, register, top_k

MAX_LEVEL = 30
_PROGRESS_EVERY = 1000


@register
class HNSWIndex(BaseIndex):
    """HNSW graph index.

    ``M`` is the number of links a new node gets per layer (layer 0 may hold
    up to ``2 * M``). ``ef_construction`` is how many candidates the insert
    search keeps; larger builds a better graph more slowly. ``heuristic``
    picks between the paper's neighbour selection heuristic (Algorithm 4, the
    default) and plain "keep the M closest" (Algorithm 3).
    """

    kind = "hnsw"

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        *,
        M: int = 16,
        ef_construction: int = 200,
        seed: int = 0,
        heuristic: bool = True,
    ) -> None:
        super().__init__(dim, metric)
        for name, value, lo, hi in (
            ("M", M, 2, 512),
            ("ef_construction", ef_construction, 1, 100_000),
            ("seed", seed, 0, 2**63 - 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise UsageError(f"{name} must be a whole number from {lo} to {hi}, not {value!r}")
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = max(ef_construction, M)
        self.seed = seed
        self.heuristic = bool(heuristic)
        self._ml = 1.0 / math.log(M)
        # cosine distance is 1 - dot, inner-product distance is 0 - dot.
        self._shift = np.float32(1.0 if self.metric == "cosine" else 0.0)

        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._levels = np.empty(0, dtype=np.int8)
        self._links0 = np.empty((0, self.M0), dtype=np.int32)
        self._cnt0 = np.empty(0, dtype=np.int16)
        self._up_off = np.empty(0, dtype=np.int32)
        self._up_links = np.empty((0, self.M), dtype=np.int32)
        self._up_cnt = np.empty(0, dtype=np.int16)
        self._up_rows = 0
        self._entry = -1
        self._max_level = -1
        self._count = 0  # nodes in the graph (the base class's _n lags during add)
        # "Have I seen this node during the current search?" without clearing
        # an array per search: a node is visited when its stamp equals _tick.
        self._stamp = np.empty(0, dtype=np.int32)
        self._tick = 0

    # ---------------------------------------------------------------- helpers

    def _level_for(self, slot: int) -> int:
        """Random layer for a new node: floor(-ln(U) * mL), as in Algorithm 1.

        Seeded by (seed, slot) so that the same data in the same order gives
        the same levels on every machine, including after a save and load.
        """
        u = random.Random(self.seed * 1_000_003 + slot).random()
        return min(int(-math.log(1.0 - u) * self._ml), MAX_LEVEL)

    def _new_tick(self) -> int:
        self._tick += 1
        if self._tick >= 2**31 - 1:
            self._stamp[:] = 0
            self._tick = 1
        return self._tick

    def _dist(self, q: np.ndarray, slots: np.ndarray) -> np.ndarray:
        return exact(self.metric, q, self._vecs[slots])

    def _neighbours(self, slot: int, level: int) -> np.ndarray:
        if level == 0:
            return self._links0[slot, : self._cnt0[slot]]
        row = self._up_off[slot] + level - 1
        return self._up_links[row, : self._up_cnt[row]]

    def _set_neighbours(self, slot: int, level: int, nbrs: np.ndarray) -> None:
        # Unused cells are kept at -1 so that the same data and seed always
        # produce a byte-identical index file (and no stale memory is saved).
        if level == 0:
            self._links0[slot, : len(nbrs)] = nbrs
            self._links0[slot, len(nbrs) :] = -1
            self._cnt0[slot] = len(nbrs)
        else:
            row = self._up_off[slot] + level - 1
            self._up_links[row, : len(nbrs)] = nbrs
            self._up_links[row, len(nbrs) :] = -1
            self._up_cnt[row] = len(nbrs)

    # ----------------------------------------------------------------- search

    def _greedy(self, q: np.ndarray, ep: int, ep_d: float, level: int) -> tuple[int, float]:
        """Walk downhill on one layer until no neighbour is closer (ef = 1)."""
        while True:
            nbrs = self._neighbours(ep, level)
            if nbrs.shape[0] == 0:
                return ep, ep_d
            d = self._dist(q, nbrs)
            best = int(d.argmin())
            if d[best] >= ep_d:
                return ep, ep_d
            ep, ep_d = int(nbrs[best]), float(d[best])

    def _search_layer(
        self, q: np.ndarray, entry: list[tuple[float, int]], ef: int, level: int
    ) -> list[tuple[float, int]]:
        """Algorithm 2 (SEARCH-LAYER): best-first search keeping the ``ef`` closest.

        ``cand`` is a min-heap of nodes whose neighbours have not been looked
        at yet. ``res`` is a max-heap (distances negated) of the best ``ef``
        nodes so far. The loop ends when the closest unexplored candidate is
        farther than the worst kept result: nothing reachable from it can
        improve the answer by the greedy rule.
        """
        tick = self._new_tick()
        stamp = self._stamp
        vecs, l2, shift = self._vecs, self.metric == "l2", self._shift
        early_stop = bugs.on("hnsw_early_stop")
        cand = list(entry)
        res = [(-d, s) for d, s in entry]
        cand.sort()
        res.sort()
        for _, s in entry:
            stamp[s] = tick
        while cand:
            d, c = heappop(cand)
            worst = -res[0][0]
            if d > worst:
                break
            if early_stop and len(res) >= 2 and d > -max(res)[0]:
                break
            nbrs = self._neighbours(c, level)
            nbrs = nbrs[stamp[nbrs] != tick]
            if nbrs.shape[0] == 0:
                continue
            stamp[nbrs] = tick
            # Distances to all unvisited neighbours in one NumPy call
            # (the same arithmetic as distance.exact, inlined for speed).
            rows = vecs[nbrs]
            if l2:
                rows -= q
                dn = einsum("ij,ij->i", rows, rows)
            else:
                dn = shift - rows @ q
            if len(res) >= ef:
                keep = dn < worst
                nbrs, dn = nbrs[keep], dn[keep]
            for dd, s in zip(dn.tolist(), nbrs.tolist()):  # noqa: B905 - same length
                if len(res) < ef:
                    heappush(cand, (dd, s))
                    heappush(res, (-dd, s))
                elif dd < -res[0][0]:
                    heappush(cand, (dd, s))
                    heapreplace(res, (-dd, s))
        return [(-nd, s) for nd, s in res]

    def _search_layer0_masked(
        self, q: np.ndarray, ep: int, ep_d: float, ef: int, ok: np.ndarray
    ) -> list[tuple[float, int]]:
        """Layer-0 search when some slots must not be returned.

        Tombstoned or filtered-out nodes are still walked through (they keep
        the graph connected) but only allowed nodes enter the result heap.
        """
        tick = self._new_tick()
        stamp = self._stamp
        links0, cnt0 = self._links0, self._cnt0
        vecs, l2, shift = self._vecs, self.metric == "l2", self._shift
        stamp[ep] = tick
        cand = [(ep_d, ep)]
        res: list[tuple[float, int]] = [(-ep_d, ep)] if ok[ep] else []
        while cand:
            d, c = heappop(cand)
            full = len(res) >= ef
            if full and d > -res[0][0]:
                break
            nbrs = links0[c, : cnt0[c]]
            nbrs = nbrs[stamp[nbrs] != tick]
            if nbrs.shape[0] == 0:
                continue
            stamp[nbrs] = tick
            rows = vecs[nbrs]
            if l2:
                rows -= q
                dn = einsum("ij,ij->i", rows, rows)
            else:
                dn = shift - rows @ q
            if full:
                keep = dn < -res[0][0]
                nbrs, dn = nbrs[keep], dn[keep]
            allowed = ok[nbrs].tolist()
            for dd, s, good in zip(dn.tolist(), nbrs.tolist(), allowed):  # noqa: B905
                if len(res) < ef:
                    heappush(cand, (dd, s))
                    if good:
                        heappush(res, (-dd, s))
                elif dd < -res[0][0]:
                    heappush(cand, (dd, s))
                    if good:
                        heapreplace(res, (-dd, s))
        return [(-nd, s) for nd, s in res]

    def _search_params(self, k: int, params: dict[str, Any]) -> dict[str, Any]:
        ef = params.pop("ef", None)
        flat_below = params.pop("flat_below", 0.03)
        super()._search_params(k, params)
        if ef is None:
            ef = max(k, 64)
        if isinstance(ef, bool) or not isinstance(ef, (int, np.integer)) or ef < 1:
            raise UsageError("ef must be a whole number of at least 1")
        if isinstance(flat_below, bool) or not isinstance(flat_below, (int, float)):
            raise UsageError("flat_below must be a number between 0 and 1")
        if not 0.0 <= flat_below <= 1.0:
            raise UsageError("flat_below must be a number between 0 and 1")
        return {"ef": max(int(ef), k), "flat_below": float(flat_below), "scan": None}

    def _search_one(
        self, q: np.ndarray, k: int, ok: np.ndarray | None, opts: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Algorithm 5 (K-NN-SEARCH)."""
        ef = opts["ef"]
        if ok is not None and bugs.on("tombstone_leak"):
            ok = None
        post_filter = None
        if ok is not None and bugs.on("filter_after_topk"):
            ok, post_filter = None, ok
        if ok is not None:
            # A very selective filter makes the graph walk wade through
            # thousands of forbidden nodes. Below a cut-off it is faster and
            # exact to scan the few allowed vectors directly.
            if opts["scan"] is None:
                allowed = np.flatnonzero(ok)
                opts["scan"] = allowed if allowed.shape[0] <= opts["flat_below"] * self._n else ()
            if len(opts["scan"]):
                allowed = opts["scan"]
                return top_k(allowed, self._dist(q, allowed), k)
        ep = self._entry
        ep_d = float(self._dist(q, np.array([ep]))[0])
        for level in range(self._max_level, 0, -1):
            ep, ep_d = self._greedy(q, ep, ep_d, level)
        if ok is None:
            found = self._search_layer(q, [(ep_d, ep)], ef, 0)
        else:
            found = self._search_layer0_masked(q, ep, ep_d, ef, ok)
        found.sort()
        if post_filter is not None:
            found = [pair for pair in found[:k] if post_filter[pair[1]]]
        found = found[:k]
        slots = np.fromiter((s for _, s in found), dtype=np.int64, count=len(found))
        dists = np.fromiter((d for d, _ in found), dtype=np.float32, count=len(found))
        return slots, dists

    # ----------------------------------------------------------------- insert

    def _select(
        self, slots: np.ndarray, dists: np.ndarray, m: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Choose up to ``m`` links from candidates sorted by distance.

        With ``heuristic`` off this is Algorithm 3: the ``m`` closest.

        With it on this is Algorithm 4 (without the optional extend and
        keep-pruned steps, the same choice hnswlib makes): go through the
        candidates from closest to farthest and keep one only if it is closer
        to the new node than to every candidate already kept. The effect is
        that links spread out in different directions instead of all pointing
        into one tight cluster, which is what keeps clusters connected to each
        other.
        """
        if not self.heuristic or slots.shape[0] < m:
            return slots[:m], dists[:m]
        between = pairwise(self.metric, self._vecs[slots])
        blocked = np.zeros(slots.shape[0], dtype=bool)
        chosen = [0]
        i = 0
        while len(chosen) < m:
            # Candidate e is ruled out once it is nearer to a kept node than
            # to the new node itself.
            blocked |= between[i] < dists
            rest = np.flatnonzero(~blocked[i + 1 :])
            if rest.shape[0] == 0:
                break
            i += 1 + int(rest[0])
            chosen.append(i)
        return slots[chosen], dists[chosen]

    def _link_back(self, nbr: int, slot: int, d: float, level: int) -> None:
        """Add the reverse link ``nbr -> slot``; re-select if ``nbr`` is full."""
        cap = self.M0 if level == 0 else self.M
        current = self._neighbours(nbr, level)
        if current.shape[0] < cap:
            self._set_neighbours(nbr, level, np.append(current, slot))
            return
        cand = np.append(current, slot).astype(np.int32)
        cd = self._dist(self._vecs[nbr], cand)
        cd[-1] = d
        order = np.argsort(cd, kind="stable")
        kept, _ = self._select(cand[order], cd[order], cap)
        self._set_neighbours(nbr, level, kept)

    def _insert(self, slot: int) -> None:
        """Algorithm 1 (INSERT)."""
        level = self._level_for(slot)
        self._levels[slot] = level
        self._cnt0[slot] = 0
        if level > 0:
            self._up_links = _grow(self._up_links, self._up_rows + level, fill=-1)
            self._up_cnt = _grow(self._up_cnt, self._up_rows + level)
            self._up_links[self._up_rows : self._up_rows + level] = -1
            self._up_cnt[self._up_rows : self._up_rows + level] = 0
            self._up_off[slot] = self._up_rows
            self._up_rows += level
        else:
            self._up_off[slot] = -1
        self._count = slot + 1
        if self._entry < 0:
            self._entry, self._max_level = slot, level
            return

        q = self._vecs[slot]
        ep = self._entry
        ep_d = float(self._dist(q, np.array([ep]))[0])
        # Phase 1: above the new node's top layer, just walk towards it.
        for lc in range(self._max_level, level, -1):
            ep, ep_d = self._greedy(q, ep, ep_d, lc)
        # Phase 2: on each layer the node lives on, find candidates and link.
        entry = [(ep_d, ep)]
        backlinks = not bugs.on("hnsw_no_backlinks")
        for lc in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(q, entry, self.ef_construction, lc)
            found.sort()
            slots = np.fromiter((s for _, s in found), dtype=np.int32, count=len(found))
            dists = np.fromiter((d for d, _ in found), dtype=np.float32, count=len(found))
            nbrs, nd = self._select(slots, dists, self.M)
            self._set_neighbours(slot, lc, nbrs)
            if backlinks:
                for nbr, d in zip(nbrs.tolist(), nd.tolist(), strict=True):
                    self._link_back(nbr, slot, d, lc)
            entry = found
        if level > self._max_level and not bugs.on("hnsw_stale_entry"):
            self._entry, self._max_level = slot, level

    def _add_slots(self, start: int, vecs: np.ndarray, progress: Progress) -> None:
        n = vecs.shape[0]
        end = start + n
        self._vecs = _grow(self._vecs, end)
        self._levels = _grow(self._levels, end)
        self._links0 = _grow(self._links0, end, fill=-1)
        self._links0[start:end] = -1
        self._cnt0 = _grow(self._cnt0, end)
        self._up_off = _grow(self._up_off, end)
        self._stamp = _grow(self._stamp, end, fill=0)
        self._vecs[start:end] = vecs
        saved = (self._entry, self._max_level, self._up_rows)
        try:
            for i in range(n):
                self._insert(start + i)
                if progress and (i + 1) % _PROGRESS_EVERY == 0:
                    progress(i + 1, n)
        except BaseException:
            self._unlink_from(start, saved)
            raise
        if progress:
            progress(n, n)

    def _unlink_from(self, start: int, saved: tuple[int, int, int]) -> None:
        """Undo a half-finished add (for example after Ctrl-C): drop links to new slots."""
        self._entry, self._max_level, self._up_rows = saved
        self._count = start
        for links, counts, rows in (
            (self._links0, self._cnt0, start),
            (self._up_links, self._up_cnt, self._up_rows),
        ):
            for row in range(rows):
                cur = links[row, : counts[row]]
                keep = cur[cur < start]
                if keep.shape[0] != cur.shape[0]:
                    links[row, : keep.shape[0]] = keep
                    links[row, keep.shape[0] :] = -1
                    counts[row] = keep.shape[0]

    # ------------------------------------------------------------ persistence

    def _vector_at(self, slot: int) -> np.ndarray:
        return self._vecs[slot].copy()

    def _params(self) -> dict[str, Any]:
        return {
            "M": self.M,
            "ef_construction": self.ef_construction,
            "seed": self.seed,
            "heuristic": self.heuristic,
            "entry": self._entry,
            "max_level": self._max_level,
        }

    def _sections(self) -> dict[str, np.ndarray]:
        n = self._n
        return {
            "vectors": self._vecs[:n],
            "levels": self._levels[:n],
            "links0": self._links0[:n],
            "cnt0": self._cnt0[:n],
            "up_off": self._up_off[:n],
            "up_links": self._up_links[: self._up_rows],
            "up_cnt": self._up_cnt[: self._up_rows],
        }

    @classmethod
    def _blank(cls, meta: dict[str, Any]) -> HNSWIndex:
        p = meta["params"]
        self = cls(
            meta["dim"],
            meta["metric"],
            M=p["M"],
            ef_construction=p["ef_construction"],
            seed=p["seed"],
            heuristic=bool(p["heuristic"]),
        )
        self._entry, self._max_level = p["entry"], p["max_level"]
        return self

    def _restore(self, sections: dict[str, np.ndarray]) -> None:
        n = self._n
        self._vecs = _section(sections, "vectors", (n, self.dim), np.float32)
        self._levels = _section(sections, "levels", (n,), np.int8)
        self._links0 = _section(sections, "links0", (n, self.M0), np.int32)
        self._cnt0 = _section(sections, "cnt0", (n,), np.int16)
        self._up_off = _section(sections, "up_off", (n,), np.int32)
        up = sections.get("up_cnt")
        rows = int(up.shape[0]) if up is not None and up.ndim == 1 else 0
        self._up_links = _section(sections, "up_links", (rows, self.M), np.int32)
        self._up_cnt = _section(sections, "up_cnt", (rows,), np.int16)
        self._up_rows = rows
        self._count = n
        self._stamp = np.zeros(n, dtype=np.int32)
        self._tick = 0
        for name in ("_entry", "_max_level"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CorruptIndexError(f"index header field {name[1:]!r} is not a whole number")

    def memory(self) -> dict[str, int]:
        out = super().memory()
        out["visited stamps (rebuilt on load)"] = self._n * 4
        return out

    # ------------------------------------------------------------------ check

    def check(self, deep: bool = True) -> dict[str, Any]:
        """Verify the graph invariants. See :func:`annlite.graphcheck.check_hnsw`."""
        from annlite.graphcheck import check_hnsw

        return check_hnsw(self, deep=deep)

    def compact(self) -> HNSWIndex:
        """Rebuild the graph from the live vectors only (a full re-insert)."""
        fresh = HNSWIndex(
            self.dim,
            self.metric,
            M=self.M,
            ef_construction=self.ef_construction,
            seed=self.seed,
            heuristic=self.heuristic,
        )
        live = np.flatnonzero(~self._deleted[: self._n])
        if live.shape[0]:
            fresh._adopt(self._vecs[live], self._ids[live])
        fresh._next_id = max(fresh._next_id, self._next_id)
        return fresh
