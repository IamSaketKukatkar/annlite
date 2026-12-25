"""Deliberately planted bugs, used to prove that the checks can fail.

A test suite that has never been seen to fail proves little. Each name below
switches on one realistic mistake somewhere in the library. ``annlite mutants``
(and ``tests/test_mutants.py``) turn them on one at a time and require that the
self-check battery in :mod:`annlite.selfcheck` notices every one of them.

Nothing is active unless code calls :func:`planted`; there is no environment
variable or CLI flag that turns a bug on for normal use.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

BUGS: dict[str, str] = {
    "hnsw_no_backlinks": "HNSW insert links the new node to its neighbours but not back",
    "hnsw_stale_entry": "HNSW entry point is not moved up when a taller node arrives",
    "hnsw_early_stop": "HNSW layer search stops at the best result instead of the worst",
    "tombstone_leak": "deleted vectors still come back from HNSW search",
    "filter_after_topk": "filter is applied after picking the top k instead of before",
    "ivf_probe_off_by_one": "IVF search scans nprobe - 1 cells",
    "ivf_wrong_cell": "IVF add files every vector under its second-nearest centroid",
    "pq_table_shifted": "PQ distance table is read with the sub-vector index shifted by one",
    "pq_encode_farthest": "PQ encoder picks the farthest codeword instead of the nearest",
    "kmeans_empty_cells": "k-means leaves empty clusters with a NaN centroid",
    "storage_skip_crc": "index loader does not compare section checksums",
}

ACTIVE: frozenset[str] = frozenset()


def on(name: str) -> bool:
    """True when the planted bug ``name`` is switched on."""
    return name in ACTIVE


@contextmanager
def planted(name: str) -> Iterator[None]:
    """Switch one planted bug on for the duration of a ``with`` block."""
    global ACTIVE
    if name not in BUGS:
        raise KeyError(f"unknown planted bug: {name}")
    before = ACTIVE
    ACTIVE = before | {name}
    try:
        yield
    finally:
        ACTIVE = before
