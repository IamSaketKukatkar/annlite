"""A two-minute tour of the library on real SIFT vectors.

    python examples/library_tour.py

Uses the 10,000-vector ANN_SIFT10K set that ships in tests/data.
"""

from __future__ import annotations

import os
import tempfile

from annlite import HNSWIndex, IVFPQIndex, load_index, vecio
from annlite.flat import exact_knn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "tests", "data")


def main() -> None:
    base = vecio.read_vectors(os.path.join(DATA, "siftsmall_base.bvecs"))
    queries = vecio.read_vectors(os.path.join(DATA, "siftsmall_query.fvecs"))
    print(f"{base.shape[0]:,} base vectors, {queries.shape[0]} queries, {base.shape[1]} dims")

    truth, _ = exact_knn(base, queries, 10)

    index = HNSWIndex(dim=128, metric="l2", M=16, ef_construction=100)
    index.add(base)
    ids, dists = index.search(queries, k=10, ef=50)
    overlap = sum(len(set(a) & set(b)) for a, b in zip(ids.tolist(), truth.tolist(), strict=True))
    print(f"hnsw: {overlap / truth.size:.3f} of the true neighbours found at ef=50")
    print(f"query 0 -> ids {ids[0, :3].tolist()}, squared distances {dists[0, :3].tolist()}")

    # Deletes are tombstones: the vector can never be returned again.
    index.delete(ids[0, :1])
    again, _ = index.search(queries[0], k=3, ef=50)
    print(f"after deleting id {int(ids[0, 0])}, query 0 -> ids {again[0].tolist()}")

    # Filtered search: only even ids may be returned.
    even, _ = index.search(queries[0], k=3, ef=50, allow=lambda i: i % 2 == 0)
    print(f"only even ids -> {even[0].tolist()}")

    # Save, reload (every checksum is verified), same answers.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sift.ann")
        size = index.save(path)
        loaded = load_index(path)
        same = (loaded.search(queries, 10, ef=50)[0] == index.search(queries, 10, ef=50)[0]).all()
        print(f"saved {size:,} bytes; reloaded index gives identical answers: {bool(same)}")

    # The same data in 16 bytes per vector instead of 512.
    small = IVFPQIndex(dim=128, nlist=64, pq_m=16)
    small.train(base)
    small.add(base)
    codes = small.memory()["list_codes"]
    print(f"ivfpq: codes take {codes / len(small):.0f} bytes per vector")


if __name__ == "__main__":
    main()
