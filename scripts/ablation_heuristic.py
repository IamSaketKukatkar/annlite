"""HNSW neighbour selection: the paper's heuristic (Algorithm 4) versus "M closest" (Algorithm 3).

    python scripts/ablation_heuristic.py base.fvecs queries.fvecs --limit 100000 --out result.json

Builds the same data twice with the same M, ef_construction and seed, changing
only the selection rule, then reports recall@10 per ef and graph statistics.
"""

from __future__ import annotations

import argparse
import json
import sys

from annlite import HNSWIndex, bench, vecio
from annlite.distance import prepare
from annlite.flat import exact_knn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("queries")
    ap.add_argument("--limit", type=int, default=100_000)
    ap.add_argument("--queries-limit", type=int, default=1000)
    ap.add_argument("--metric", default="l2")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef", default="10,20,40,80,160")
    ap.add_argument("--out")
    args = ap.parse_args()

    base = vecio.read_vectors(args.base, args.limit)
    queries = vecio.read_vectors(args.queries, args.queries_limit)
    truth, _ = exact_knn(base, queries, 10, args.metric)
    base_p, queries_p = prepare(args.metric, base), prepare(args.metric, queries)
    out = {"vectors": int(base.shape[0]), "queries": int(queries.shape[0]), "metric": args.metric,
           "M": args.M, "ef_construction": args.ef_construction, "machine": bench.machine_info(),
           "variants": []}  # fmt: skip
    for heuristic in (True, False):
        index = HNSWIndex(base.shape[1], args.metric, M=args.M,
                          ef_construction=args.ef_construction, heuristic=heuristic)  # fmt: skip
        index.add(base)
        stats = index.check()["stats"]
        recalls = {}
        for ef in (int(v) for v in args.ef.split(",")):
            found, _ = index.search(queries, 10, ef=ef)
            recalls[ef] = round(
                bench.recall_at_k(args.metric, base_p, queries_p, found, truth, 10), 4
            )
        variant = {
            "selection": "heuristic (Algorithm 4)" if heuristic else "M closest (Algorithm 3)",
            "build_seconds": round(index.build_seconds, 1),
            "mean_degree_layer0": stats["mean_degree_layer0"],
            "unreachable_layer0": stats["unreachable_layer0"],
            "no_incoming_link_layer0": stats["no_incoming_link_layer0"],
            "recall@10": recalls,
        }
        out["variants"].append(variant)
        print(json.dumps(variant), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
