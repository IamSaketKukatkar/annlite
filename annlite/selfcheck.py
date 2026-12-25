"""A battery of correctness checks, and the mutation run that proves they bite.

:func:`run_battery` builds every index type over a small data set and checks
properties that must hold whatever the data is: graph invariants, agreement
with exact search, deletes and filters being honoured, the PQ arithmetic, the
file checksums. :func:`run_mutants` then switches on each planted bug from
:mod:`annlite.bugs` in turn and reports which checks noticed.

The default data is synthetic (a seeded mixture of Gaussian clusters, labelled
as such in the output). The test suite also runs the battery on real SIFT
vectors.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np

from annlite import bugs
from annlite.bench import recall_at_k
from annlite.errors import AnnliteError, CorruptIndexError
from annlite.flat import FlatIndex, exact_knn
from annlite.hnsw import HNSWIndex
from annlite.index import BaseIndex, load_index
from annlite.ivf import IVFFlatIndex
from annlite.ivfpq import IVFPQIndex
from annlite.kmeans import kmeans

K = 10
NLIST = 16


def synthetic_clusters(
    n: int = 800, dim: int = 16, clusters: int = 20, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic test input: points scattered around random cluster centres."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 4.0, size=(clusters, dim))
    base = centres[rng.integers(0, clusters, size=n)] + rng.normal(0.0, 1.0, size=(n, dim))
    queries = centres[rng.integers(0, clusters, size=60)] + rng.normal(0.0, 1.0, size=(60, dim))
    return base.astype(np.float32), queries.astype(np.float32)


def _build_all(base: np.ndarray) -> dict[str, BaseIndex]:
    dim = base.shape[1]
    out: dict[str, BaseIndex] = {
        "flat": FlatIndex(dim),
        "hnsw": HNSWIndex(dim, M=8, ef_construction=64, seed=3),
        "ivf": IVFFlatIndex(dim, nlist=NLIST, seed=3),
        "ivfpq": IVFPQIndex(dim, nlist=NLIST, pq_m=dim // 4, seed=3, store_vectors=True),
    }
    for index in out.values():
        if hasattr(index, "train"):
            index.train(base)
        index.add(base)
    return out


def _full(index: BaseIndex) -> dict[str, Any]:
    """Search options that make an IVF index scan every cell and HNSW look widely."""
    if index.kind == "hnsw":
        return {"ef": 128}
    if index.kind == "ivf":
        return {"nprobe": NLIST}
    if index.kind == "ivfpq":
        return {"nprobe": NLIST, "rerank": 8}
    return {}


def run_battery(
    base: np.ndarray | None = None, queries: np.ndarray | None = None
) -> list[dict[str, Any]]:
    """Run every check. Returns one ``{"check", "ok", "detail"}`` entry per check."""
    if base is None or queries is None:
        base, queries = synthetic_clusters()
    n = base.shape[0]
    results: list[dict[str, Any]] = []

    def check(name: str, fn: Callable[[], str | None]) -> None:
        try:
            problem = fn()
        except AnnliteError as exc:
            problem = f"raised {type(exc).__name__}: {exc}"
        except (ValueError, IndexError, KeyError, FloatingPointError, ZeroDivisionError) as exc:
            problem = f"crashed with {type(exc).__name__}: {exc}"
        results.append({"check": name, "ok": problem is None, "detail": problem or "ok"})

    try:
        idx = _build_all(base)
    except (AnnliteError, ValueError, IndexError) as exc:
        return [
            {"check": "build all indexes", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        ]
    truth, truth_d = exact_knn(base, queries, K)
    hnsw, ivf, ivfpq = idx["hnsw"], idx["ivf"], idx["ivfpq"]

    def graph_invariants() -> str | None:
        errors = hnsw.check()["errors"]
        return errors[0] if errors else None

    def graph_connected() -> str | None:
        stats = hnsw.check()["stats"]
        reach = stats.get("reachable_per_layer", [0])[0]
        if reach < 0.99 * n:
            return f"only {reach} of {n} nodes reachable from the entry point on layer 0"
        return None

    def hnsw_recall() -> str | None:
        found, _ = hnsw.search(queries, K, ef=64)
        r = recall_at_k("l2", base, queries, found, truth, K)
        return None if r >= 0.95 else f"recall@{K} at ef=64 is {r:.3f}, expected at least 0.95"

    def ivf_exact() -> str | None:
        found, dist = ivf.search(queries, K, nprobe=NLIST)
        if not np.array_equal(found, truth):
            return "IVF with nprobe = nlist returned different ids from exact search"
        if not np.allclose(dist, truth_d, rtol=1e-5, atol=1e-6):
            return "IVF with nprobe = nlist returned different distances from exact search"
        return None

    def ivf_cells() -> str | None:
        for index in (ivf, ivfpq):
            errors = index.check()["errors"]
            if errors:
                return f"{index.kind}: {errors[0]}"
        return None

    def pq_adc() -> str | None:
        found, dist = ivfpq.search(queries[:20], K, nprobe=NLIST)
        for qi in range(found.shape[0]):
            for slot, d in zip(found[qi].tolist(), dist[qi].tolist(), strict=True):
                want = float(((queries[qi] - ivfpq.reconstruct(slot)) ** 2).sum())
                if abs(want - d) > 1e-3 * max(1.0, want):
                    return (
                        f"table distance {d:.4f} differs from the distance to the "
                        f"decoded vector {want:.4f}"
                    )
        return None

    def pq_error() -> str | None:
        cells = ivfpq._assign[:n]
        residual = base - ivfpq._centroids[cells]
        decoded = ivfpq.pq.decode(ivfpq.pq.encode(residual))
        err = float(((residual - decoded) ** 2).sum(axis=1).mean())
        energy = float((residual**2).sum(axis=1).mean())
        if not err < 0.5 * energy:
            return f"quantization error {err:.3f} is not well below residual energy {energy:.3f}"
        return None

    def ivfpq_rerank() -> str | None:
        found, _ = ivfpq.search(queries, K, nprobe=NLIST, rerank=8)
        r = recall_at_k("l2", base, queries, found, truth, K)
        return None if r >= 0.95 else f"IVF-PQ recall with re-ranking is {r:.3f}, expected 0.95"

    def kmeans_degenerate() -> str | None:
        points = np.repeat(np.eye(5, 8, dtype=np.float32), 40, axis=0)
        centroids = kmeans(points, 16, iters=5, seed=1)
        if not np.isfinite(centroids).all():
            return "k-means produced a NaN centroid for an empty cluster"
        return None

    def deletes() -> str | None:
        rng = np.random.default_rng(11)
        gone = rng.choice(n, size=n // 5, replace=False)
        alive = np.setdiff1d(np.arange(n), gone)
        live_truth, _ = exact_knn(base[alive], queries, K)
        live_truth = alive[live_truth]
        gone_set = set(gone.tolist())
        for name, index in _build_all(base).items():
            index.delete(gone)
            found, _ = index.search(queries, K, **_full(index))
            if gone_set & set(found.ravel().tolist()):
                return f"{name}: a deleted id came back from search"
            if name in ("flat", "ivf") and not np.array_equal(found, live_truth):
                return f"{name}: results after delete differ from exact search over live vectors"
            r = recall_at_k("l2", base, queries, found, live_truth, K)
            if r < 0.9:
                return f"{name}: recall after delete is {r:.3f}"
            packed = index.compact()
            if len(packed) != alive.shape[0] or packed.n_deleted:
                return f"{name}: compact kept tombstoned vectors"
            again, _ = packed.search(queries, K, **_full(packed))
            if recall_at_k("l2", base, queries, again, live_truth, K) < 0.9:
                return f"{name}: recall after compact dropped"
        return None

    def filters() -> str | None:
        rng = np.random.default_rng(12)
        for share in (0.5, 0.1, 0.01):
            allowed = np.sort(rng.choice(n, size=max(K, int(n * share)), replace=False))
            sub_truth, _ = exact_knn(base[allowed], queries, K)
            sub_truth = allowed[sub_truth]
            ok = set(allowed.tolist()) | {-1}
            for name, index in idx.items():
                found, _ = index.search(queries, K, allow=allowed, **_full(index))
                if not set(found.ravel().tolist()) <= ok:
                    return f"{name}: returned an id outside the filter ({share:.0%} allowed)"
                short = int((found < 0).sum())
                if short:
                    return (
                        f"{name}: {short} empty result slots although {allowed.shape[0]} "
                        f"vectors pass the filter ({share:.0%} allowed)"
                    )
                r = recall_at_k("l2", base, queries, found, sub_truth, K)
                if r < (1.0 if name in ("flat", "ivf") else 0.9):
                    return f"{name}: filtered recall is {r:.3f} with {share:.0%} allowed"
        return None

    def files() -> str | None:
        rng = np.random.default_rng(13)
        tmp = tempfile.mkdtemp(prefix="annlite-selfcheck-")
        path = os.path.join(tmp, "index.ann")
        bad = os.path.join(tmp, "damaged.ann")
        try:
            for name, big in idx.items():
                want = big.search(queries, K, **_full(big))
                big.save(path)
                got = load_index(path).search(queries, K, **_full(big))
                if not (np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1])):
                    return f"{name}: answers changed after save and load"
                with open(path, "rb") as fh:
                    blob = bytearray(fh.read())
                for _ in range(40):
                    pos = int(rng.integers(0, len(blob)))
                    bit = 1 << int(rng.integers(0, 8))
                    blob[pos] ^= bit
                    with open(bad, "wb") as fh:
                        fh.write(blob)
                    blob[pos] ^= bit
                    try:
                        damaged = load_index(bad)
                    except CorruptIndexError:
                        continue
                    got = damaged.search(queries, K, **_full(big))
                    same = np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1])
                    if not same or damaged.build_seconds != big.build_seconds:
                        return f"{name}: a flipped bit at byte {pos} was not detected"
                    # Only padding between sections may change without harm.
                    if blob[pos] != 0:
                        return f"{name}: a flipped bit at byte {pos} was not detected"
        finally:
            for leftover in (path, bad):
                if os.path.exists(leftover):
                    os.remove(leftover)
            os.rmdir(tmp)
        return None

    check("hnsw graph invariants (degree, links, layers, entry point)", graph_invariants)
    check("hnsw layer 0 reachable from the entry point", graph_connected)
    check("hnsw recall against exact search", hnsw_recall)
    check("ivf with nprobe = nlist equals exact search", ivf_exact)
    check("ivf vectors filed under their nearest centroid", ivf_cells)
    check("pq table distance equals distance to decoded vector", pq_adc)
    check("pq quantization error well below residual energy", pq_error)
    check("ivfpq recall with exact re-ranking", ivfpq_rerank)
    check("k-means survives empty clusters", kmeans_degenerate)
    check("deleted ids never returned; compact drops them", deletes)
    check("filtered search stays inside the filter and fills k", filters)
    check("save/load round trip and bit flips detected", files)
    return results


def run_mutants(
    log: Callable[[str], None] | None = None, names: list[str] | None = None
) -> dict[str, Any]:
    """Battery with no bug (must pass), then once per planted bug (must fail)."""
    clean = run_battery()
    clean_ok = all(r["ok"] for r in clean)
    if log:
        log(f"clean run: {sum(r['ok'] for r in clean)}/{len(clean)} checks pass")
    mutants = []
    for name in names if names is not None else list(bugs.BUGS):
        description = bugs.BUGS[name]
        with bugs.planted(name):
            failed = [r for r in run_battery() if not r["ok"]]
        mutants.append(
            {
                "bug": name,
                "description": description,
                "caught": bool(failed),
                "caught_by": [r["check"] for r in failed],
                "first_detail": failed[0]["detail"] if failed else None,
            }
        )
        if log:
            log(f"{name}: {'caught' if failed else 'MISSED'}")
    return {
        "data": "synthetic: 800 points in 16 dimensions around 20 seeded Gaussian clusters",
        "clean": clean,
        "clean_ok": clean_ok,
        "mutants": mutants,
        "caught": sum(m["caught"] for m in mutants),
        "total": len(mutants),
        "ok": clean_ok and all(m["caught"] for m in mutants),
    }


def format_mutants(report: dict[str, Any]) -> str:
    lines = [f"data: {report['data']}", "", "without any planted bug:"]
    for r in report["clean"]:
        lines.append(f"  {'pass' if r['ok'] else 'FAIL'}  {r['check']}")
        if not r["ok"]:
            lines.append(f"        {r['detail']}")
    lines.append("")
    lines.append("with one planted bug switched on:")
    for m in report["mutants"]:
        lines.append(f"  {'caught' if m['caught'] else 'MISSED'}  {m['bug']}: {m['description']}")
        if m["caught"]:
            lines.append(f"          by: {m['caught_by'][0]}")
            lines.append(f"          -> {m['first_detail']}")
    lines.append("")
    lines.append(
        f"{report['caught']} of {report['total']} planted bugs caught; clean run "
        f"{'passes' if report['clean_ok'] else 'FAILS'}"
    )
    return "\n".join(lines)
