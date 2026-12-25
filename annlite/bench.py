"""The benchmark: recall@k against exact search, versus queries per second.

How each number is produced:

* **recall@k**: for every query, the fraction of the ``k`` returned vectors
  that are at least as close as the true ``k``-th nearest neighbour, averaged
  over queries. (Counting by distance instead of by id means two vectors at
  exactly the same distance are both accepted; this is the definition
  ann-benchmarks uses.) The truth comes from a ground-truth file or from
  :func:`annlite.flat.exact_knn`.
* **QPS**: queries are sent one at a time through the public ``search``
  method on one thread; QPS is the number of queries divided by the total
  wall-clock time. p50 and p99 are per-query latencies from the same loop.
  "CPU ms" is the processor time the process used per query; on an idle
  machine it equals the mean latency, on a busy one it is the steadier number.
* **bytes per vector**: the size of the saved index file divided by the
  number of vectors, plus the breakdown by array.
"""

from __future__ import annotations

import math
import os
import platform
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np

from annlite.distance import exact, prepare
from annlite.errors import DataError, UsageError
from annlite.flat import FlatIndex, exact_knn
from annlite.hnsw import HNSWIndex
from annlite.index import BaseIndex, load_index
from annlite.ivf import IVFFlatIndex
from annlite.ivfpq import IVFPQIndex

Log = Callable[[str], None]
KINDS = ("flat", "hnsw", "ivf", "ivfpq")


def recall_at_k(
    metric: str, base: np.ndarray, queries: np.ndarray, found: np.ndarray, truth: np.ndarray, k: int
) -> float:
    """Mean recall@k. ``base`` and ``queries`` must already be prepared for ``metric``."""
    if truth.shape[1] < k:
        raise UsageError(f"ground truth has {truth.shape[1]} neighbours per query, need {k}")
    hits = 0
    for i in range(queries.shape[0]):
        q = queries[i]
        kth = float(exact(metric, q, base[truth[i, k - 1 : k]])[0])
        got = np.unique(found[i][found[i] >= 0])
        if got.shape[0] == 0:
            continue
        d = exact(metric, q, base[got])
        hits += min(k, int((d <= kth + 1e-6 * max(1.0, abs(kth))).sum()))
    return hits / (queries.shape[0] * k)


def default_pq_m(dim: int) -> int:
    """Largest divisor of ``dim`` that gives sub-vectors of at least 8 dimensions."""
    for m in range(max(1, dim // 8), 0, -1):
        if dim % m == 0:
            return m
    return 1


def default_nlist(n: int) -> int:
    return max(1, round(math.sqrt(n)))


def machine_info() -> dict[str, Any]:
    try:
        load = [round(v, 2) for v in os.getloadavg()]
    except (AttributeError, OSError):  # not available on Windows
        load = None
    return {
        "load_average_1_5_15_min": load,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "blas_thread_env": {
            name: os.environ.get(name)
            for name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    }


def _progress(log: Log | None, label: str) -> Callable[[int, int], None] | None:
    if log is None:
        return None
    state = {"t0": time.perf_counter(), "last": time.perf_counter(), "finished": False}

    def report(done: int, total: int) -> None:
        now = time.perf_counter()
        if state["finished"]:
            return  # the last batch and the end-of-add call can both report 100 %
        if now - state["last"] >= 10.0 or done == total:
            state["last"] = now
            state["finished"] = done == total
            log(f"  {label}: {done:,}/{total:,} ({now - state['t0']:.0f} s)")

    return report


def build_index(
    kind: str,
    base: np.ndarray,
    metric: str,
    params: dict[str, Any],
    log: Log | None = None,
    ids: np.ndarray | None = None,
) -> BaseIndex:
    """Create, train (if needed) and fill one index. Shared by ``build`` and ``bench``."""
    dim = base.shape[1]
    seed = params.get("seed", 0)
    index: BaseIndex
    if kind == "flat":
        index = FlatIndex(dim, metric)
    elif kind == "hnsw":
        index = HNSWIndex(
            dim,
            metric,
            M=params.get("M", 16),
            ef_construction=params.get("ef_construction", 200),
            seed=seed,
            heuristic=params.get("heuristic", True),
        )
    elif kind in ("ivf", "ivfpq"):
        nlist = params.get("nlist") or default_nlist(base.shape[0])
        if kind == "ivf":
            index = IVFFlatIndex(dim, metric, nlist=nlist, seed=seed)
        else:
            index = IVFPQIndex(
                dim,
                metric,
                nlist=nlist,
                pq_m=params.get("pq_m") or default_pq_m(dim),
                pq_bits=params.get("pq_bits", 8),
                store_vectors=params.get("store_vectors", False),
                seed=seed,
            )
        train_size = params.get("train_size") or max(100_000, 64 * nlist)
        sample = base
        if base.shape[0] > train_size:
            rng = np.random.default_rng(seed)
            sample = base[np.sort(rng.choice(base.shape[0], size=train_size, replace=False))]
        if log:
            log(f"  {kind}: training on {sample.shape[0]:,} vectors")
        index.train(sample, iters=params.get("train_iters", 20))
    else:
        raise UsageError(f"unknown index type {kind!r}; choose from {', '.join(KINDS)}")
    index.add(base, ids=ids, progress=_progress(log, f"{kind} add"))
    return index


def _cache_name(kind: str, metric: str, n: int, params: dict[str, Any]) -> str:
    parts = [kind, metric, f"n{n}"]
    parts += [f"{key}{params[key]}" for key in sorted(params) if params[key] is not None]
    return "-".join(str(p) for p in parts).replace(" ", "") + ".ann"


def time_queries(
    index: BaseIndex, queries: np.ndarray, k: int, search: dict[str, Any], repeat: int
) -> tuple[np.ndarray, dict[str, float]]:
    """Run every query once per repeat; report the repeat with the median total time."""
    nq = queries.shape[0]
    found = np.empty((nq, k), dtype=np.int64)
    for i in range(min(nq, 20)):  # warm-up, not timed
        index.search(queries[i], k, **search)
    runs = []
    for _ in range(repeat):
        lat = np.empty(nq)
        clock = time.perf_counter
        cpu0 = time.process_time()
        for i in range(nq):
            t0 = clock()
            ids, _ = index.search(queries[i], k, **search)
            lat[i] = clock() - t0
            found[i] = ids[0]
        runs.append((lat, time.process_time() - cpu0))
    runs.sort(key=lambda run: float(run[0].sum()))
    lat, cpu = runs[len(runs) // 2]
    return found, {
        "qps": nq / float(lat.sum()),
        "p50_ms": float(np.percentile(lat, 50)) * 1e3,
        "p99_ms": float(np.percentile(lat, 99)) * 1e3,
        "mean_ms": float(lat.mean()) * 1e3,
        # CPU time this process actually used. On a busy machine the wall
        # clock also counts time spent waiting for a core; this does not.
        "cpu_ms": cpu / nq * 1e3,
    }


def _heap_after_load(path: str) -> int:
    """Bytes of Python and NumPy heap held after loading the index from disk."""
    tracemalloc.start()
    try:
        loaded = load_index(path)
        current, _ = tracemalloc.get_traced_memory()
        del loaded
    finally:
        tracemalloc.stop()
    return int(current)


def run_bench(
    base: np.ndarray,
    queries: np.ndarray,
    truth: np.ndarray | None,
    *,
    metric: str = "l2",
    k: int = 10,
    kinds: tuple[str, ...] = KINDS,
    build: dict[str, Any] | None = None,
    ef: tuple[int, ...] = (10, 20, 40, 80, 160, 320),
    nprobe: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    rerank: tuple[int, ...] = (0, 10),
    repeat: int = 1,
    index_dir: str | None = None,
    measure_heap: bool = True,
    log: Log | None = None,
) -> dict[str, Any]:
    """Build (or load from ``index_dir``) each index, sweep its search knob, measure."""
    build = dict(build or {})
    n, dim = base.shape
    if queries.shape[1] != dim:
        raise DataError(f"base vectors have {dim} dimensions but queries have {queries.shape[1]}")
    if k > n:
        raise UsageError(f"k={k} is larger than the number of base vectors ({n})")
    if truth is None:
        if log:
            log(f"computing exact ground truth for {queries.shape[0]:,} queries")
        truth, _ = exact_knn(base, queries, k, metric, progress=_progress(log, "ground truth"))
    if truth.shape[0] < queries.shape[0]:
        raise DataError(
            f"ground truth covers {truth.shape[0]} queries but there are {queries.shape[0]}"
        )
    if truth.size and (int(truth.min()) < 0 or int(truth.max()) >= n):
        raise DataError("ground truth refers to rows outside the base vectors")
    base_p = prepare(metric, base)
    queries_p = prepare(metric, queries)

    # One plan per index to build. IVF-PQ gets two when re-ranking is asked
    # for: codes only (the small one) and codes plus raw vectors.
    plans: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    for kind in kinds:
        params: dict[str, Any] = {"seed": build.get("seed", 0)}
        if kind == "flat":
            plans.append((kind, params, [{}]))
        elif kind == "hnsw":
            params.update(
                M=build.get("M", 16),
                ef_construction=build.get("ef_construction", 200),
                heuristic=build.get("heuristic", True),
            )
            plans.append((kind, params, [{"ef": e} for e in ef]))
        else:
            nlist = build.get("nlist") or default_nlist(n)
            params.update(
                nlist=nlist,
                train_size=build.get("train_size"),
                train_iters=build.get("train_iters", 20),
            )
            probes = sorted({min(p, nlist) for p in nprobe})
            if kind == "ivf":
                plans.append((kind, params, [{"nprobe": p} for p in probes]))
                continue
            params.update(
                pq_m=build.get("pq_m") or default_pq_m(dim), pq_bits=build.get("pq_bits", 8)
            )
            if 0 in rerank:
                plain = dict(params, store_vectors=False)
                plans.append((kind, plain, [{"nprobe": p} for p in probes]))
            extra = [r for r in rerank if r > 0]
            if extra:
                raw = dict(params, store_vectors=True)
                plans.append(
                    (kind, raw, [{"nprobe": p, "rerank": r} for r in extra for p in probes])
                )

    rows: list[dict[str, Any]] = []
    indexes: list[dict[str, Any]] = []
    for kind, params, sweeps in plans:
        path = None
        tmp_dir = None
        if index_dir:
            path = os.path.join(index_dir, _cache_name(kind, metric, n, params))
        index = None
        if path and os.path.exists(path):
            index = load_index(path)
            if index.dim != dim or index.n_slots != n or index.n_deleted:
                raise DataError(f"{path} was built from different data; delete it and re-run")
            if log:
                log(f"{kind}: loaded {path}")
        if index is None:
            if log:
                log(f"{kind}: building over {n:,} vectors")
            index = build_index(kind, base, metric, params, log)
            if path is None:
                tmp_dir = tempfile.mkdtemp(prefix="annlite-bench-")
                path = os.path.join(tmp_dir, "index.ann")
            index.save(path)
        file_bytes = os.path.getsize(path)
        heap = _heap_after_load(path) if measure_heap else None
        if tmp_dir:
            os.remove(path)
            os.rmdir(tmp_dir)

        shown = {
            key: value
            for key, value in params.items()
            if key not in ("seed", "train_size", "train_iters") and value is not None
        }
        memory = index.memory()
        info: dict[str, Any] = {
            "index": kind,
            "build": shown,
            "vectors": n,
            "build_seconds": round(index.build_seconds, 2),
            "file_bytes": file_bytes,
            "bytes_per_vector": round(file_bytes / n, 1),
            "heap_bytes_after_load": heap,
            "memory": memory,
        }
        if kind == "hnsw":
            stats = index.check(deep=True)["stats"]
            info["graph"] = {
                key: stats[key]
                for key in (
                    "top_layer",
                    "nodes_per_layer",
                    "mean_degree_layer0",
                    "max_degree_layer0",
                    "unreachable_layer0",
                    "no_incoming_link_layer0",
                )
                if key in stats
            }
        indexes.append(info)

        for search in sweeps:
            found, timing = time_queries(index, queries, k, search, repeat)
            row = {
                "index": kind,
                "build": shown,
                "search": search,
                f"recall@{k}": round(recall_at_k(metric, base_p, queries_p, found, truth, k), 4),
                "qps": round(timing["qps"], 1),
                "p50_ms": round(timing["p50_ms"], 3),
                "p99_ms": round(timing["p99_ms"], 3),
                "cpu_ms": round(timing["cpu_ms"], 3),
            }
            rows.append(row)
            if log:
                log(
                    f"  {kind} {_fmt_params(search) or '-'}: recall@{k} "
                    f"{row[f'recall@{k}']:.4f}, {row['qps']:,.0f} QPS"
                )
        del index

    return {
        "k": k,
        "metric": metric,
        "base_vectors": n,
        "dim": dim,
        "queries": int(queries.shape[0]),
        "repeat": repeat,
        "machine": machine_info(),
        "results": rows,
        "indexes": indexes,
    }


def _fmt_params(params: dict[str, Any]) -> str:
    short = {"ef_construction": "efC", "store_vectors": "raw", "heuristic": "heuristic"}
    out = []
    for key, value in params.items():
        if key == "heuristic" and value is True:
            continue
        if key == "store_vectors" and value is False:
            continue
        if key == "rerank" and not value:
            continue
        if key == "pq_bits" and value == 8:
            continue
        out.append(f"{short.get(key, key)}={value}")
    return " ".join(out)


def _table(header: list[str], body: list[list[str]], markdown: bool) -> str:
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in body]
        return "\n".join(lines)
    widths = [max(len(header[i]), *(len(r[i]) for r in body)) for i in range(len(header))]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)).rstrip()]
    lines += [
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in body
    ]
    return "\n".join(lines)


def format_report(report: dict[str, Any], markdown: bool = False) -> str:
    k = report["k"]
    m = report["machine"]
    out = [
        f"annlite bench: {report['base_vectors']:,} base vectors, {report['dim']} dimensions, "
        f"{report['queries']:,} queries, metric {report['metric']}, k={k}",
        f"machine: {m['platform']}, {m['cpus']} CPUs, Python {m['python']}, NumPy {m['numpy']}; "
        "one query at a time on one Python thread",
    ]
    if m.get("load_average_1_5_15_min"):
        load = ", ".join(f"{v:.2f}" for v in m["load_average_1_5_15_min"])
        out.append(f"system load average when the report was written (1, 5, 15 min): {load}")
    out.append("")
    body = [
        [
            r["index"],
            _fmt_params(r["build"]) or "-",
            _fmt_params(r["search"]) or "-",
            f"{r[f'recall@{k}']:.4f}",
            f"{r['qps']:,.0f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
            f"{r['cpu_ms']:.2f}",
        ]
        for r in report["results"]
    ]
    out.append(
        _table(
            ["index", "build", "search", f"recall@{k}", "QPS", "p50 ms", "p99 ms", "CPU ms"],
            body,
            markdown,
        )
    )
    out.append("")
    body = []
    for info in report["indexes"]:
        n = info["vectors"]
        parts = ", ".join(
            f"{name} {size / n:.1f}"
            for name, size in sorted(info["memory"].items(), key=lambda kv: -kv[1])
            if size / n >= 0.05
        )
        heap = info["heap_bytes_after_load"]
        body.append(
            [
                info["index"],
                _fmt_params(info["build"]) or "-",
                f"{info['build_seconds']:,.1f}",
                f"{info['file_bytes'] / 1e6:,.1f}",
                f"{info['bytes_per_vector']:,.1f}",
                f"{heap / n:,.1f}" if heap is not None else "-",
                parts,
            ]
        )
    out.append(
        _table(
            [
                "index",
                "build",
                "build s",
                "file MB",
                "file bytes/vector",
                "heap bytes/vector after load",
                "bytes/vector by array",
            ],
            body,
            markdown,
        )
    )
    for info in report["indexes"]:
        if "graph" in info:
            g = info["graph"]
            out.append("")
            out.append(
                f"hnsw graph: {g['top_layer'] + 1} layers {g['nodes_per_layer']}, mean layer-0 "
                f"degree {g['mean_degree_layer0']}, max {g['max_degree_layer0']}, "
                f"{g['unreachable_layer0']:,} nodes not reachable from the entry point"
            )
    return "\n".join(out) + "\n"


def best_recalls(report: dict[str, Any]) -> dict[str, float]:
    """Best recall reached by each index type (used by the ``--min-recall`` gate)."""
    key = f"recall@{report['k']}"
    best: dict[str, float] = {}
    for row in report["results"]:
        best[row["index"]] = max(best.get(row["index"], 0.0), row[key])
    return best
