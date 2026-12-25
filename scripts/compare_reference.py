"""Run hnswlib and FAISS on the same data as annlite and print one table.

Dev-only: needs ``pip install -e ".[compare]"``. The annlite package never
imports hnswlib or faiss; this script exists to answer two questions honestly:

1. Is annlite's *recall* at a given parameter setting in line with mature
   implementations of the same algorithms? (A correctness signal.)
2. How much *slower* is a NumPy implementation than optimised C++? (A lot.)

Every library gets the same parameters, the same queries one at a time on one
thread, the same recall function and the same clock.

    python scripts/compare_reference.py base.fvecs queries.fvecs --gt gt.ivecs \
        --annlite-dir bench-data/idx --out docs/results/compare.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from annlite import bench, vecio
from annlite.distance import prepare
from annlite.index import load_index


def timed(search, queries: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    found = np.empty((queries.shape[0], k), dtype=np.int64)
    for i in range(min(20, queries.shape[0])):
        search(queries[i : i + 1])
    t0, c0 = time.perf_counter(), time.process_time()
    for i in range(queries.shape[0]):
        found[i] = search(queries[i : i + 1])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    return found, (queries.shape[0] / wall, cpu / queries.shape[0] * 1e3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("queries")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--metric", choices=("l2", "cosine"), default="l2")
    ap.add_argument("--annlite-dir", required=True, help="--index-dir of an earlier annlite bench")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef", default="10,20,40,80,160,320")
    ap.add_argument("--nlist", type=int, default=0)
    ap.add_argument("--nprobe", default="1,2,4,8,16,32,64")
    ap.add_argument("--pq-m", type=int, default=0)
    ap.add_argument("--build-threads", type=int, default=os.cpu_count())
    ap.add_argument("--skip", default="", help="comma list: hnswlib,faiss,annlite")
    ap.add_argument("--kinds", default="hnsw,ivf,ivfpq", help="index types to run")
    ap.add_argument("--queries-limit", type=int, help="use only the first N queries")
    ap.add_argument("--out")
    args = ap.parse_args()

    import faiss
    import hnswlib

    k = 10
    base = vecio.read_vectors(args.base)
    queries = vecio.read_vectors(args.queries, args.queries_limit)
    truth = vecio.read_array(args.gt, args.queries_limit)
    kinds = set(args.kinds.split(","))
    n, dim = base.shape
    base_p, queries_p = prepare(args.metric, base), prepare(args.metric, queries)
    efs = [int(v) for v in args.ef.split(",")]
    probes = [int(v) for v in args.nprobe.split(",")]
    nlist = args.nlist or bench.default_nlist(n)
    pq_m = args.pq_m or bench.default_pq_m(dim)
    skip = set(args.skip.split(","))
    rows: list[dict] = []

    def record(lib, index, build_s, threads, param, found, qps):
        recall = bench.recall_at_k(args.metric, base_p, queries_p, found, truth, k)
        rows.append(
            {
                "library": lib,
                "index": index,
                "build_seconds": round(build_s, 1),
                "build_threads": threads,
                "search": param,
                "recall@10": round(recall, 4),
                "qps": round(qps[0], 1),
                "cpu_ms": round(qps[1], 4),
            }
        )
        print(
            f"{lib:8} {index:8} {param:14} recall {recall:.4f}  {qps[0]:10,.0f} QPS  "
            f"{qps[1]:8.3f} CPU ms/query",
            flush=True,
        )

    # ------------------------------------------------------------- annlite
    if "annlite" not in skip:
        for name in sorted(os.listdir(args.annlite_dir)):
            if not name.endswith(".ann") or f"-{args.metric}-n{n}-" not in name:
                continue
            if name.split("-")[0] not in kinds:
                continue
            index = load_index(os.path.join(args.annlite_dir, name))
            if index.kind == "hnsw" and index.M == args.M:
                for ef in efs:
                    found, qps = timed(
                        lambda q, ef=ef, ix=index: ix.search(q, k, ef=ef)[0][0], queries, k
                    )
                    record("annlite", "hnsw", index.build_seconds, 1, f"ef={ef}", found, qps)
            elif index.kind == "ivf" and index.nlist == nlist:
                for p in probes:
                    found, qps = timed(
                        lambda q, p=p, ix=index: ix.search(q, k, nprobe=p)[0][0], queries, k
                    )
                    record("annlite", "ivf", index.build_seconds, 1, f"nprobe={p}", found, qps)
            elif index.kind == "ivfpq" and index.nlist == nlist and not index.store_vectors:
                for p in probes:
                    found, qps = timed(
                        lambda q, p=p, ix=index: ix.search(q, k, nprobe=p)[0][0], queries, k
                    )
                    record("annlite", "ivfpq", index.build_seconds, 1, f"nprobe={p}", found, qps)
            del index

    # ------------------------------------------------------------- hnswlib
    if "hnswlib" not in skip and "hnsw" in kinds:
        space = "l2" if args.metric == "l2" else "cosine"
        h = hnswlib.Index(space=space, dim=dim)
        h.init_index(max_elements=n, ef_construction=args.ef_construction, M=args.M, random_seed=0)
        h.set_num_threads(args.build_threads)
        t0 = time.perf_counter()
        h.add_items(base)
        build = time.perf_counter() - t0
        h.set_num_threads(1)
        for ef in efs:
            h.set_ef(max(ef, k))
            found, qps = timed(lambda q: h.knn_query(q, k=k)[0][0], queries, k)
            record("hnswlib", "hnsw", build, args.build_threads, f"ef={ef}", found, qps)
        del h

    # --------------------------------------------------------------- faiss
    if "faiss" not in skip:
        metric = faiss.METRIC_L2 if args.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        data, qs = (base, queries) if args.metric == "l2" else (base_p, queries_p)

        if "hnsw" in kinds:
            faiss.omp_set_num_threads(args.build_threads)
            f = faiss.IndexHNSWFlat(dim, args.M, metric)
            f.hnsw.efConstruction = args.ef_construction
            t0 = time.perf_counter()
            f.add(data)
            build = time.perf_counter() - t0
            faiss.omp_set_num_threads(1)
            for ef in efs:
                f.hnsw.efSearch = max(ef, k)
                found, qps = timed(lambda q, ix=f: ix.search(q, k)[1][0], qs, k)
                record("faiss", "hnsw", build, args.build_threads, f"ef={ef}", found, qps)
            del f

        rng = np.random.default_rng(0)
        train_n = min(n, max(100_000, 64 * nlist))
        sample = data[np.sort(rng.choice(n, size=train_n, replace=False))]
        for label, make in (
            ("ivf", lambda quant: faiss.IndexIVFFlat(quant, dim, nlist, metric)),
            ("ivfpq", lambda quant: faiss.IndexIVFPQ(quant, dim, nlist, pq_m, 8, metric)),
        ):
            if label not in kinds:
                continue
            faiss.omp_set_num_threads(args.build_threads)
            quant = faiss.IndexFlatL2(dim) if args.metric == "l2" else faiss.IndexFlatIP(dim)
            f = make(quant)
            t0 = time.perf_counter()
            f.train(sample)
            f.add(data)
            build = time.perf_counter() - t0
            faiss.omp_set_num_threads(1)
            for p in probes:
                f.nprobe = min(p, nlist)
                found, qps = timed(lambda q, ix=f: ix.search(q, k)[1][0], qs, k)
                record("faiss", label, build, args.build_threads, f"nprobe={p}", found, qps)
            del f, quant

    report = {
        "base_vectors": n,
        "dim": dim,
        "queries": int(queries.shape[0]),
        "metric": args.metric,
        "params": {
            "M": args.M,
            "ef_construction": args.ef_construction,
            "nlist": nlist,
            "pq_m": pq_m,
        },
        "versions": {
            "faiss": faiss.__version__,
            "hnswlib": getattr(hnswlib, "__version__", "unknown"),
            "numpy": np.__version__,
        },
        "machine": bench.machine_info(),
        "rows": rows,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
