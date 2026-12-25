"""Filtered search on an HNSW index: graph walk versus exact scan of the allowed set.

    python scripts/filter_bench.py index.ann base.fvecs queries.fvecs --out result.json

For each selectivity (share of ids the filter lets through) a random allowed
set is drawn, the exact answer over that set is computed, and the HNSW index
is queried twice: forced to walk the graph (``flat_below=0``) and forced to
scan the allowed vectors (``flat_below=1``). This is the measurement behind
the default cut-off ``flat_below=0.03``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from annlite import bench, load_index, vecio
from annlite.distance import prepare
from annlite.flat import exact_knn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("base")
    ap.add_argument("queries")
    ap.add_argument("--shares", default="0.5,0.2,0.1,0.05,0.03,0.01,0.001")
    ap.add_argument("--ef", type=int, default=100)
    ap.add_argument("--queries-limit", type=int, default=200)
    ap.add_argument("--out")
    args = ap.parse_args()

    index = load_index(args.index)
    base = vecio.read_vectors(args.base, index.n_slots)
    queries = vecio.read_vectors(args.queries, args.queries_limit)
    base_p, queries_p = prepare(index.metric, base), prepare(index.metric, queries)
    n, k = base.shape[0], 10
    rng = np.random.default_rng(0)
    rows = []
    print(f"{n:,} vectors, {queries.shape[0]} queries, ef={args.ef}, metric {index.metric}")
    print(f"{'allowed':>8} {'mode':>11} {'recall@10':>10} {'QPS':>9} {'ms/query':>9}")
    for share in (float(s) for s in args.shares.split(",")):
        allowed = np.sort(rng.choice(n, size=max(k, int(n * share)), replace=False))
        truth, _ = exact_knn(base[allowed], queries, k, index.metric)
        truth = allowed[truth]
        for mode, flat_below in (("graph walk", 0.0), ("exact scan", 1.0)):
            found = np.empty((queries.shape[0], k), dtype=np.int64)
            t0 = time.perf_counter()
            for i in range(queries.shape[0]):
                found[i] = index.search(
                    queries[i], k, allow=allowed, ef=args.ef, flat_below=flat_below
                )[0][0]
            dt = time.perf_counter() - t0
            recall = bench.recall_at_k(index.metric, base_p, queries_p, found, truth, k)
            row = {
                "allowed_share": share,
                "allowed": int(allowed.shape[0]),
                "mode": mode,
                "recall@10": round(recall, 4),
                "qps": round(queries.shape[0] / dt, 1),
                "ms_per_query": round(dt / queries.shape[0] * 1e3, 2),
                "empty_slots": int((found < 0).sum()),
            }
            rows.append(row)
            print(
                f"{share:>8.1%} {mode:>11} {recall:>10.4f} {row['qps']:>9,.0f} "
                f"{row['ms_per_query']:>9.2f}",
                flush=True,
            )
    # Note: each call above rebuilds the allowed-slot mask (and for the scan
    # path the allowed list); real callers pay that once per batch of queries.
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {"vectors": n, "ef": args.ef, "machine": bench.machine_info(), "rows": rows},
                fh,
                indent=2,
            )
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
