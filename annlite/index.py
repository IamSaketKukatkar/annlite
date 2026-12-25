"""What every index type shares: ids, tombstones, filters, save and load.

Vocabulary used throughout the package:

* A **slot** is a row number inside an index, handed out in insertion order
  and never reused. Graph links and inverted lists store slots.
* An **id** is the caller's 64-bit name for a vector. By default ids are
  0, 1, 2, ... and equal the slot, in which case no id table is kept at all.
* A **tombstone** marks a slot as deleted. The vector stays where it is (an
  HNSW graph still walks through it) but it can never be returned.
  ``compact()`` builds a fresh index without the tombstoned slots.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from annlite import storage
from annlite.distance import check_metric, prepare
from annlite.errors import CorruptIndexError, UsageError

Allow = Iterable[int] | np.ndarray | Callable[[np.ndarray], np.ndarray] | None
Progress = Callable[[int, int], None] | None

_REGISTRY: dict[str, type[BaseIndex]] = {}
MAX_DIM = 65536


def register(cls: type[BaseIndex]) -> type[BaseIndex]:
    _REGISTRY[cls.kind] = cls
    return cls


def _grow(arr: np.ndarray, need: int, fill: Any = None) -> np.ndarray:
    """Return ``arr`` with room for at least ``need`` rows (capacity doubles)."""
    if need <= arr.shape[0]:
        return arr
    cap = max(need, arr.shape[0] * 2, 64)
    new = np.empty((cap, *arr.shape[1:]), dtype=arr.dtype)
    new[: arr.shape[0]] = arr
    if fill is not None:
        new[arr.shape[0] :] = fill
    return new


def as_vectors(x: Any, dim: int, what: str = "vectors") -> np.ndarray:
    """Validate and convert user input to a 2-D float32 array of width ``dim``."""
    try:
        arr = np.asarray(x)
    except (ValueError, TypeError):
        raise UsageError(f"{what} must be a rectangular array of numbers") from None
    if arr.dtype == object or arr.dtype.kind not in "fiub":
        raise UsageError(f"{what} must be numeric, not {arr.dtype}")
    if arr.ndim == 1 and arr.shape[0] == dim:
        arr = arr.reshape(1, dim)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise UsageError(
            f"{what} must have shape (n, {dim}); got {tuple(int(s) for s in arr.shape)}"
        )
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise UsageError(f"{what} contain NaN or infinity")
    return arr


class BaseIndex:
    """Common behaviour. Subclasses implement the hooks at the bottom."""

    kind = ""

    def __init__(self, dim: int, metric: str = "l2") -> None:
        if not isinstance(dim, (int, np.integer)) or isinstance(dim, bool):
            raise UsageError("dim must be a whole number")
        if not 1 <= int(dim) <= MAX_DIM:
            raise UsageError(f"dim must be between 1 and {MAX_DIM}, not {dim}")
        self.dim = int(dim)
        self.metric = check_metric(metric)
        self._n = 0
        self._ids = np.empty(0, dtype=np.int64)
        self._deleted = np.zeros(0, dtype=bool)
        self._n_deleted = 0
        # While ids are exactly 0..n-1 no lookup table is needed.
        self._sequential = True
        self._id_map: dict[int, int] | None = None
        self._next_id = 0
        self.build_seconds = 0.0

    # ------------------------------------------------------------------ sizes

    def __len__(self) -> int:
        """Number of live (not deleted) vectors."""
        return self._n - self._n_deleted

    @property
    def n_slots(self) -> int:
        return self._n

    @property
    def n_deleted(self) -> int:
        return self._n_deleted

    def ids(self) -> np.ndarray:
        """Ids of all live vectors, in insertion order."""
        return self._ids[: self._n][~self._deleted[: self._n]].copy()

    # -------------------------------------------------------------------- add

    def add(self, vectors: Any, ids: Any = None, progress: Progress = None) -> np.ndarray:
        """Add vectors. Returns their ids (generated as max id + 1, ... if not given)."""
        vecs = as_vectors(vectors, self.dim)
        n = vecs.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)
        self._require_ready_for_add()
        if self._n + n > np.iinfo(np.int32).max:
            raise UsageError("an index holds at most 2^31 - 1 vectors")
        new_ids = self._check_new_ids(ids, n)
        start = self._n
        next_before = self._next_id
        t0 = time.perf_counter()
        self._ids = _grow(self._ids, start + n)
        self._deleted = _grow(self._deleted, start + n, fill=False)
        self._ids[start : start + n] = new_ids
        self._deleted[start : start + n] = False
        if self._sequential and not np.array_equal(
            new_ids, np.arange(start, start + n, dtype=np.int64)
        ):
            self._sequential = False
        if self._id_map is not None:
            for off, ident in enumerate(new_ids.tolist()):
                self._id_map[ident] = start + off
        self._next_id = max(self._next_id, int(new_ids.max()) + 1)
        try:
            self._add_slots(start, prepare(self.metric, vecs), progress)
        except BaseException:
            # Roll the id bookkeeping back so a failed add leaves a usable index.
            self._n = start
            self._next_id = next_before
            self._id_map = None
            self._sequential = bool(
                np.array_equal(self._ids[:start], np.arange(start, dtype=np.int64))
            )
            raise
        self._n = start + n
        self.build_seconds += time.perf_counter() - t0
        return new_ids

    def _check_new_ids(self, ids: Any, n: int) -> np.ndarray:
        if ids is None:
            return np.arange(self._next_id, self._next_id + n, dtype=np.int64)
        try:
            arr = np.asarray(ids)
        except (ValueError, TypeError):
            raise UsageError("ids must be a list of whole numbers") from None
        if arr.dtype.kind not in "iu" or arr.ndim != 1:
            raise UsageError("ids must be a 1-D list of whole numbers")
        if arr.shape[0] != n:
            raise UsageError(f"got {n} vectors but {arr.shape[0]} ids")
        if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(np.int64).max:
            raise UsageError("ids must fit in a signed 64-bit integer")
        arr = arr.astype(np.int64)
        if arr.size and int(arr.min()) < 0:
            raise UsageError("ids must not be negative")
        if np.unique(arr).shape[0] != n:
            raise UsageError("ids must be unique within one add call")
        slots = self._slots_of(arr)
        live = slots >= 0
        if live.any():
            raise UsageError(
                f"id {int(arr[live][0])} is already in the index (delete it first to replace it)"
            )
        return arr

    # ----------------------------------------------------------------- lookup

    def _map(self) -> dict[int, int]:
        if self._id_map is None:
            live = np.flatnonzero(~self._deleted[: self._n])
            self._id_map = dict(zip(self._ids[live].tolist(), live.tolist(), strict=True))
        return self._id_map

    def _slots_of(self, ids: np.ndarray) -> np.ndarray:
        """Slot of each id, or -1 where the id is unknown or deleted."""
        ids = np.asarray(ids, dtype=np.int64)
        if self._sequential:
            slots = np.where((ids >= 0) & (ids < self._n), ids, -1)
            inside = slots >= 0
            slots[inside] = np.where(self._deleted[slots[inside]], -1, slots[inside])
            return slots
        table = self._map()
        return np.fromiter((table.get(i, -1) for i in ids.tolist()), dtype=np.int64, count=len(ids))

    def __contains__(self, ident: int) -> bool:
        return bool(self._slots_of(np.array([ident], dtype=np.int64))[0] >= 0)

    def get(self, ident: int) -> np.ndarray:
        """The stored vector for ``ident``.

        For cosine this is the unit-length version. For IVF-PQ without stored
        raw vectors it is the lossy reconstruction from the codes.
        """
        slot = int(self._slots_of(np.array([ident], dtype=np.int64))[0])
        if slot < 0:
            raise UsageError(f"id {ident} is not in the index")
        return self._vector_at(slot)

    # ----------------------------------------------------------------- delete

    def delete(self, ids: Any, missing_ok: bool = False) -> int:
        """Tombstone the given ids. Returns how many vectors were deleted."""
        try:
            arr = np.unique(np.asarray(list(ids) if not isinstance(ids, np.ndarray) else ids))
        except (ValueError, TypeError):
            raise UsageError("ids must be a list of whole numbers") from None
        if arr.size == 0:
            return 0
        if arr.dtype.kind not in "iu":
            raise UsageError("ids must be whole numbers")
        arr = arr.astype(np.int64)
        slots = self._slots_of(arr)
        if not missing_ok and (slots < 0).any():
            raise UsageError(f"id {int(arr[slots < 0][0])} is not in the index")
        slots = slots[slots >= 0]
        self._deleted[slots] = True
        self._n_deleted += int(slots.size)
        if self._id_map is not None:
            for ident in self._ids[slots].tolist():
                self._id_map.pop(ident, None)
        return int(slots.size)

    # ----------------------------------------------------------------- search

    def _ok_mask(self, allow: Allow) -> np.ndarray | None:
        """Boolean per slot: may this slot be returned? ``None`` means all may."""
        n = self._n
        if allow is None:
            return None if self._n_deleted == 0 else ~self._deleted[:n]
        if callable(allow):
            mask = np.asarray(allow(self._ids[:n].copy()))
            if mask.shape != (n,) or mask.dtype != bool:
                raise UsageError("a filter function must return one True/False per id")
            mask = mask.copy()
        else:
            try:
                ids = np.asarray(list(allow) if not isinstance(allow, np.ndarray) else allow)
            except (ValueError, TypeError):
                raise UsageError("allow must be a list of ids or a function") from None
            if ids.size and ids.dtype.kind not in "iu":
                raise UsageError("allow must contain whole-number ids")
            slots = self._slots_of(ids.astype(np.int64).ravel())
            mask = np.zeros(n, dtype=bool)
            mask[slots[slots >= 0]] = True
        if self._n_deleted:
            mask &= ~self._deleted[:n]
        return mask

    def search(
        self, queries: Any, k: int = 10, *, allow: Allow = None, **params: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find the ``k`` nearest live vectors to each query.

        ``allow`` restricts the answer to a set of ids (a list or array of ids,
        or a function that takes an array of ids and returns a boolean array).
        Returns ``(ids, distances)``, each of shape ``(n_queries, k)``. When
        fewer than ``k`` vectors qualify the row is padded with id ``-1`` and
        distance ``inf``.
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise UsageError("k must be a whole number of at least 1")
        k = int(k)
        q = prepare(self.metric, as_vectors(queries, self.dim, "queries"))
        opts = self._search_params(k, params)
        out_ids = np.full((q.shape[0], k), -1, dtype=np.int64)
        out_d = np.full((q.shape[0], k), np.inf, dtype=np.float32)
        if self._n == 0:
            return out_ids, out_d
        ok = self._ok_mask(allow)
        if ok is not None and not ok.any():
            return out_ids, out_d
        ids = self._ids
        for i in range(q.shape[0]):
            slots, dists = self._search_one(q[i], k, ok, opts)
            m = len(slots)
            if m:
                out_ids[i, :m] = ids[slots]
                out_d[i, :m] = dists
        return out_ids, out_d

    # ---------------------------------------------------------- save and load

    def save(self, path: str) -> int:
        """Write the index to ``path`` atomically. Returns the file size in bytes."""
        n = self._n
        meta = {
            "kind": self.kind,
            "dim": self.dim,
            "metric": self.metric,
            "n_slots": n,
            "n_deleted": self._n_deleted,
            "sequential_ids": self._sequential,
            "next_id": self._next_id,
            "build_seconds": round(self.build_seconds, 3),
            "params": self._params(),
        }
        sections: dict[str, np.ndarray] = {}
        if not self._sequential:
            sections["ids"] = self._ids[:n]
        if self._n_deleted:
            sections["deleted"] = self._deleted[:n]
        sections.update(self._sections())
        return storage.write_index_file(path, meta, sections)

    @classmethod
    def _from_file(cls, meta: dict[str, Any], sections: dict[str, np.ndarray]) -> BaseIndex:
        self = cls._blank(meta)
        n = _int(meta, "n_slots", 0, np.iinfo(np.int32).max)
        self._n = n
        self._sequential = bool(meta.get("sequential_ids", True))
        if self._sequential:
            self._ids = np.arange(n, dtype=np.int64)
        else:
            self._ids = _section(sections, "ids", (n,), np.int64)
            if n and (int(self._ids.min()) < 0):
                raise CorruptIndexError("index file holds a negative id")
        if "deleted" in sections:
            raw = _section(sections, "deleted", (n,), np.uint8)
            if raw.size and int(raw.max()) > 1:
                raise CorruptIndexError("index file has an invalid tombstone flag")
            self._deleted = raw.astype(bool)
        else:
            self._deleted = np.zeros(n, dtype=bool)
        self._n_deleted = int(self._deleted.sum())
        if self._n_deleted != meta.get("n_deleted", 0):
            raise CorruptIndexError("tombstone count does not match the file header")
        live_ids = self._ids[~self._deleted]
        if np.unique(live_ids).shape[0] != live_ids.shape[0]:
            raise CorruptIndexError("index file holds the same live id twice")
        highest = int(self._ids.max()) + 1 if n else 0
        self._next_id = max(_int(meta, "next_id", 0, np.iinfo(np.int64).max), highest)
        self.build_seconds = float(meta.get("build_seconds", 0.0))
        self._restore(sections)
        return self

    # ---------------------------------------------------------------- compact

    def compact(self) -> BaseIndex:
        """A new index of the same type holding only the live vectors."""
        raise NotImplementedError

    def _adopt(self, prepared: np.ndarray, ids: np.ndarray) -> None:
        """Fill an empty index with vectors that are already prepared (used by compact)."""
        n = prepared.shape[0]
        self._ids = ids.astype(np.int64).copy()
        self._deleted = np.zeros(n, dtype=bool)
        self._sequential = bool(np.array_equal(self._ids, np.arange(n, dtype=np.int64)))
        self._next_id = int(self._ids.max()) + 1 if n else 0
        self._add_slots(0, np.ascontiguousarray(prepared), None)
        self._n = n

    # ------------------------------------------------------------------ hooks

    def _require_ready_for_add(self) -> None:
        """IVF indexes refuse vectors until they have been trained."""

    def _search_params(self, k: int, params: dict[str, Any]) -> dict[str, Any]:
        if params:
            raise UsageError(f"{self.kind} search does not take the option {sorted(params)[0]!r}")
        return {}

    def _add_slots(self, start: int, vecs: np.ndarray, progress: Progress) -> None:
        raise NotImplementedError

    def _search_one(
        self, q: np.ndarray, k: int, ok: np.ndarray | None, opts: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _vector_at(self, slot: int) -> np.ndarray:
        raise NotImplementedError

    def _params(self) -> dict[str, Any]:
        return {}

    def _sections(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    @classmethod
    def _blank(cls, meta: dict[str, Any]) -> BaseIndex:
        raise NotImplementedError

    def _restore(self, sections: dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def check(self, deep: bool = True) -> dict[str, Any]:
        """Structural self-check. Returns ``{"errors": [...], "stats": {...}}``."""
        raise NotImplementedError

    def memory(self) -> dict[str, int]:
        """Bytes held by each array, counting only the rows in use."""
        out = {name: int(arr.nbytes) for name, arr in self._sections().items()}
        if not self._sequential:
            out["ids"] = self._n * 8
        if self._n_deleted:
            out["deleted"] = self._n
        return out


def _int(meta: dict[str, Any], key: str, lo: int, hi: int) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise CorruptIndexError(f"index header field {key!r} is missing or out of range")
    return value


def _section(
    sections: dict[str, np.ndarray], name: str, shape: tuple[int, ...], dtype: Any
) -> np.ndarray:
    arr = sections.get(name)
    if arr is None:
        raise CorruptIndexError(f"index file is missing the section {name!r}")
    if arr.dtype != np.dtype(dtype) or tuple(arr.shape) != tuple(shape):
        raise CorruptIndexError(
            f"section {name!r} has shape {tuple(arr.shape)} {arr.dtype}, "
            f"expected {tuple(shape)} {np.dtype(dtype)}"
        )
    return arr


def top_k(slots: np.ndarray, dists: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` smallest distances, ties broken by slot so results are repeatable."""
    if dists.shape[0] > k:
        part = np.argpartition(dists, k - 1)[:k]
        # argpartition picks an arbitrary member of a tie at the boundary;
        # pull in everything equal to the k-th distance and let the sort decide.
        kth = dists[part].max()
        keep = np.flatnonzero(dists <= kth)
        slots, dists = slots[keep], dists[keep]
    order = np.lexsort((slots, dists))[:k]
    return slots[order], dists[order]


def load_index(path: str) -> BaseIndex:
    """Open an index file of any type. Every checksum is verified first."""
    meta, sections = storage.read_index_file(path)
    kind = meta.get("kind")
    cls = _REGISTRY.get(kind) if isinstance(kind, str) else None
    if cls is None:
        raise CorruptIndexError(f"{path}: unknown index type {kind!r}")
    try:
        index = cls._from_file(meta, sections)
        problems = index.check(deep=False)["errors"]
    except CorruptIndexError as exc:
        raise CorruptIndexError(f"{path}: {exc}") from None
    except (KeyError, TypeError, ValueError, IndexError, UsageError) as exc:
        raise CorruptIndexError(f"{path}: header does not describe a valid index ({exc})") from None
    if problems:
        raise CorruptIndexError(f"{path}: {problems[0]}")
    return index
