"""Invariants of an HNSW graph, checked from the raw arrays.

Hard invariants (any violation is an error, and ``load_index`` refuses the file):

1. Degree bounds: at most ``2 * M`` links on layer 0 and ``M`` on upper layers.
2. Every link points at an existing slot, never at the node itself, and no
   list holds the same neighbour twice.
3. Layer membership: a node linked on layer ``l`` really lives on layer ``l``
   (its own level is at least ``l``).
4. The upper-layer rows are laid out exactly as the node levels say.
5. The entry point is a node on the top layer, and the top layer is the
   highest level any node has.
6. Once there are two nodes, every node has at least one outgoing link on layer 0.

Reported, not enforced by the algorithm:

7. Reachability: how many nodes a breadth-first walk from the entry point
   reaches on each layer. The paper's pruning heuristic does not promise that
   every node stays reachable (a node's last incoming link can be pruned
   away), so the count is reported and callers choose a threshold.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from annlite.hnsw import HNSWIndex

_MAX_ERRORS = 20


def _check_rows(
    name: str, links: np.ndarray, counts: np.ndarray, cap: int, owner: np.ndarray, n: int
) -> tuple[list[str], np.ndarray]:
    """Checks 1 and 2 for one link table. Returns errors and the in-use mask."""
    errors: list[str] = []
    rows = links.shape[0]
    used = np.arange(cap)[None, :] < counts[:, None]
    if rows == 0:
        return errors, used
    if int(counts.min()) < 0 or int(counts.max()) > cap:
        bad = int(np.flatnonzero((counts < 0) | (counts > cap))[0])
        errors.append(f"{name}: row {bad} claims {int(counts[bad])} links, limit is {cap}")
        return errors, used
    vals = np.where(used, links, 0)
    if int(vals.min()) < 0 or int(vals.max()) >= n:
        bad = int(np.flatnonzero(((vals < 0) | (vals >= n)).any(axis=1))[0])
        errors.append(f"{name}: row {bad} links to a slot outside 0..{n - 1}")
        return errors, used
    self_link = (used & (links == owner[:, None])).any(axis=1)
    if self_link.any():
        errors.append(f"{name}: slot {int(owner[np.flatnonzero(self_link)[0]])} links to itself")
    # Duplicates: sort each row (unused cells pushed to distinct negatives).
    filler = -1 - np.arange(cap, dtype=np.int64)[None, :]
    srt = np.sort(np.where(used, links.astype(np.int64), filler), axis=1)
    dup = (srt[:, 1:] == srt[:, :-1]).any(axis=1)
    if dup.any():
        errors.append(
            f"{name}: slot {int(owner[np.flatnonzero(dup)[0]])} lists the same neighbour twice"
        )
    return errors, used


def _reachable(
    start: int, n: int, links: np.ndarray, used: np.ndarray, row_of: np.ndarray | None
) -> int:
    """Number of nodes a breadth-first walk from ``start`` reaches."""
    seen = np.zeros(n, dtype=bool)
    seen[start] = True
    frontier = np.array([start], dtype=np.int64)
    total = 1
    while frontier.shape[0]:
        rows = frontier if row_of is None else row_of[frontier]
        nxt = links[rows][used[rows]]
        nxt = np.unique(nxt[~seen[nxt]])
        seen[nxt] = True
        total += int(nxt.shape[0])
        frontier = nxt.astype(np.int64)
    return total


def check_hnsw(index: HNSWIndex, deep: bool = True) -> dict[str, Any]:
    n = index._n
    errors: list[str] = []
    stats: dict[str, Any] = {"vectors": n, "deleted": index._n_deleted}
    if n == 0:
        if index._entry != -1 or index._max_level != -1 or index._up_rows:
            errors.append("empty index has an entry point or upper-layer rows")
        return {"errors": errors, "stats": stats}

    levels = index._levels[:n].astype(np.int64)
    links0, cnt0 = index._links0[:n], index._cnt0[:n].astype(np.int64)
    up_off = index._up_off[:n].astype(np.int64)
    rows = index._up_rows
    up_links, up_cnt = index._up_links[:rows], index._up_cnt[:rows].astype(np.int64)

    # 4. upper-layer layout and 5. entry point.
    if int(levels.min()) < 0:
        errors.append("a node has a negative level")
        return {"errors": errors, "stats": stats}
    tall = np.flatnonzero(levels > 0)
    expect_off = np.full(n, -1, dtype=np.int64)
    expect_off[tall] = np.cumsum(levels[tall]) - levels[tall]
    if int(levels.sum()) != rows or not np.array_equal(up_off, expect_off):
        errors.append("upper-layer rows do not match the node levels")
        return {"errors": errors, "stats": stats}
    top = int(levels.max())
    entry = index._entry
    if not 0 <= entry < n:
        errors.append(f"entry point {entry} is not a valid slot")
        return {"errors": errors, "stats": stats}
    if index._max_level != top or int(levels[entry]) != top:
        errors.append(
            f"entry point is on layer {int(levels[entry])} and the index says the top is "
            f"{index._max_level}, but the tallest node is on layer {top}"
        )

    # 1 and 2 on both link tables.
    owner0 = np.arange(n, dtype=np.int64)
    errs, used0 = _check_rows("layer 0", links0, cnt0, index.M0, owner0, n)
    errors += errs
    row_owner = np.repeat(tall, levels[tall])
    row_level = (np.arange(rows, dtype=np.int64) - up_off[row_owner] + 1) if rows else row_owner
    errs_up, used_up = _check_rows("upper layers", up_links, up_cnt, index.M, row_owner, n)
    errors += errs_up
    if errs or errs_up:
        return {"errors": errors[:_MAX_ERRORS], "stats": stats}

    # 3. layer membership.
    if rows:
        too_low = used_up & (levels[np.where(used_up, up_links, 0)] < row_level[:, None])
        if too_low.any():
            bad = int(np.flatnonzero(too_low.any(axis=1))[0])
            errors.append(
                f"slot {int(row_owner[bad])} links on layer {int(row_level[bad])} to a node "
                "that does not live on that layer"
            )
    # 6. no stranded newcomers.
    lonely = np.flatnonzero(cnt0 == 0)
    if n > 1 and lonely.shape[0]:
        errors.append(f"slot {int(lonely[0])} has no outgoing links on layer 0")

    stats["top_layer"] = top
    stats["entry_point"] = entry
    stats["nodes_per_layer"] = [int((levels >= lv).sum()) for lv in range(top + 1)]
    stats["mean_degree_layer0"] = round(float(cnt0.mean()), 2)
    stats["max_degree_layer0"] = int(cnt0.max())
    stats["degree_limit_layer0"] = index.M0
    if rows:
        stats["max_degree_upper"] = int(up_cnt.max())
        stats["degree_limit_upper"] = index.M

    if deep and not errors:
        if not np.isfinite(index._vecs[:n]).all():
            errors.append("stored vectors contain NaN or infinity")
        # 7. reachability from the entry point, per layer.
        reach = [_reachable(entry, n, links0, used0, None)]
        for lv in range(1, top + 1):
            row_of = np.where(levels >= lv, up_off + lv - 1, 0)
            reach.append(_reachable(entry, n, up_links, used_up, row_of))
        stats["reachable_per_layer"] = reach
        stats["unreachable_layer0"] = n - reach[0]
        indeg = np.bincount(links0[used0], minlength=n)
        stats["no_incoming_link_layer0"] = int((indeg == 0).sum()) - (1 if n == 1 else 0)
    return {"errors": errors[:_MAX_ERRORS], "stats": stats}
