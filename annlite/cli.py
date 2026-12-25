"""Command line interface. Run ``annlite --help`` for the list of commands.

Exit codes: 0 success, 1 a check failed (corrupt index, failed ``verify``,
recall below ``--min-recall``, a planted bug not caught), 2 usage error or
unreadable input, 130 interrupted with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

from annlite import __version__, bench, storage, vecio
from annlite.distance import METRICS
from annlite.errors import AnnliteError, CorruptIndexError, DataError, UsageError
from annlite.flat import exact_knn
from annlite.index import BaseIndex, load_index

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130


# ------------------------------------------------------------ argument types


def _int_in(lo: int, hi: int | None = None):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if value < lo or (hi is not None and value > hi):
            limit = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
            raise argparse.ArgumentTypeError(f"must be {limit}, got {value}")
        return value

    return parse


def _int_list(lo: int):
    one = _int_in(lo)

    def parse(text: str) -> tuple[int, ...]:
        values = tuple(one(part) for part in text.split(",") if part.strip())
        if not values:
            raise argparse.ArgumentTypeError("expected a comma-separated list of whole numbers")
        return values

    return parse


def _fraction(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _kind_list(text: str) -> tuple[str, ...]:
    kinds = tuple(part.strip() for part in text.split(",") if part.strip())
    for kind in kinds:
        if kind not in bench.KINDS:
            raise argparse.ArgumentTypeError(
                f"unknown index type {kind!r}; choose from {', '.join(bench.KINDS)}"
            )
    if not kinds:
        raise argparse.ArgumentTypeError("expected at least one index type")
    return kinds


def _id_range(text: str) -> tuple[int, int]:
    lo, sep, hi = text.partition(":")
    try:
        a, b = int(lo), int(hi)
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:END, for example 0:5000") from None
    if not sep or a < 0 or b <= a:
        raise argparse.ArgumentTypeError("expected START:END with 0 <= START < END")
    return a, b


# ------------------------------------------------------------------- helpers


def _log(args: argparse.Namespace):
    if getattr(args, "quiet", False):
        return None

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    return log


def _emit(text: str, out: str | None) -> None:
    """Print to stdout, or write to a file atomically when ``out`` names one."""
    if out in (None, "-"):
        sys.stdout.write(text)
        return
    tmp = f"{out}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, out)
    except OSError as exc:
        raise DataError(f"cannot write {out}: {exc.strerror or exc}") from None
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _save(index: BaseIndex, path: str) -> int:
    try:
        return index.save(path)
    except OSError as exc:
        raise DataError(f"cannot write {path}: {exc.strerror or exc}") from None


def _search_opts(args: argparse.Namespace, index: BaseIndex) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    given = {"ef": args.ef, "nprobe": args.nprobe, "rerank": args.rerank}
    accepts = {"hnsw": ("ef",), "ivf": ("nprobe",), "ivfpq": ("nprobe", "rerank"), "flat": ()}
    for name, value in given.items():
        if value is None:
            continue
        if name not in accepts[index.kind]:
            raise UsageError(f"--{name} does not apply to a {index.kind} index")
        opts[name] = value
    return opts


def _build_params(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "M": args.M,
        "ef_construction": args.ef_construction,
        "heuristic": not args.no_heuristic,
        "nlist": args.nlist,
        "pq_m": args.pq_m,
        "pq_bits": args.pq_bits,
        "store_vectors": getattr(args, "store_vectors", False),
        "train_size": args.train_size,
        "train_iters": args.train_iters,
        "seed": args.seed,
    }


def _add_build_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("index parameters")
    g.add_argument("--metric", choices=METRICS, default="l2")
    g.add_argument("--M", type=_int_in(2, 512), default=16, help="hnsw: links per node (16)")
    g.add_argument(
        "--ef-construction",
        type=_int_in(1, 100_000),
        default=200,
        help="hnsw: candidates kept while inserting (200)",
    )
    g.add_argument(
        "--no-heuristic",
        action="store_true",
        help="hnsw: link to the M closest instead of using the paper's selection heuristic",
    )
    g.add_argument(
        "--nlist", type=_int_in(1, 1 << 20), help="ivf/ivfpq: number of cells (sqrt of n)"
    )
    g.add_argument("--pq-m", type=_int_in(1, 4096), help="ivfpq: bytes per vector (dim / 8)")
    g.add_argument("--pq-bits", type=_int_in(1, 8), default=8, help="ivfpq: bits per code (8)")
    g.add_argument(
        "--train-size", type=_int_in(1), help="ivf/ivfpq: vectors sampled for k-means training"
    )
    g.add_argument("--train-iters", type=_int_in(1, 1000), default=20, help="k-means rounds (20)")
    g.add_argument("--seed", type=_int_in(0, 2**31 - 1), default=0)


# ------------------------------------------------------------------ commands


def cmd_build(args: argparse.Namespace) -> int:
    base = vecio.read_vectors(args.vectors, args.limit)
    ids = vecio.read_ids(args.ids) if args.ids else None
    log = _log(args)
    if log:
        log(f"read {base.shape[0]:,} vectors of dimension {base.shape[1]} from {args.vectors}")
    t0 = time.perf_counter()
    index = bench.build_index(args.type, base, args.metric, _build_params(args), log, ids=ids)
    size = _save(index, args.output)
    print(
        f"built {index.kind} index: {len(index):,} vectors, dimension {index.dim}, "
        f"metric {index.metric}, {time.perf_counter() - t0:.1f} s"
    )
    print(f"wrote {args.output} ({size:,} bytes, {size / max(1, index.n_slots):.1f} per vector)")
    return EXIT_OK


def cmd_add(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    vecs = vecio.read_vectors(args.vectors, args.limit)
    if vecs.shape[1] != index.dim:
        raise DataError(
            f"{args.vectors} has dimension {vecs.shape[1]} but the index has {index.dim}"
        )
    ids = vecio.read_ids(args.ids) if args.ids else None
    new_ids = index.add(vecs, ids=ids, progress=bench._progress(_log(args), "add"))
    _save(index, args.output or args.index)
    print(
        f"added {len(new_ids):,} vectors (ids {int(new_ids[0])}..{int(new_ids[-1])}); "
        f"index now holds {len(index):,}"
    )
    return EXIT_OK


def cmd_delete(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    ids = (
        vecio.read_ids(args.ids_file)
        if args.ids_file
        else vecio.parse_ids(args.ids.split(","), "--ids")
    )
    if ids.size == 0:
        raise UsageError("no ids given")
    removed = index.delete(ids, missing_ok=args.missing_ok)
    _save(index, args.output or args.index)
    print(
        f"deleted {removed:,} vectors; index now holds {len(index):,} live and "
        f"{index.n_deleted:,} tombstoned"
    )
    return EXIT_OK


def cmd_compact(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    fresh = index.compact()
    size = _save(fresh, args.output)
    print(
        f"compacted: {index.n_slots:,} slots ({index.n_deleted:,} tombstoned) -> "
        f"{fresh.n_slots:,} slots; wrote {args.output} ({size:,} bytes)"
    )
    return EXIT_OK


def cmd_query(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    queries = vecio.read_vectors(args.queries, args.limit)
    if queries.shape[1] != index.dim:
        raise DataError(
            f"{args.queries} has dimension {queries.shape[1]} but the index has {index.dim}"
        )
    opts = _search_opts(args, index)
    allow: Any = None
    if args.allow:
        allow = vecio.read_ids(args.allow)
    elif args.allow_range:
        lo, hi = args.allow_range
        allow = lambda ids: (ids >= lo) & (ids < hi)  # noqa: E731
    t0 = time.perf_counter()
    ids, dists = index.search(queries, args.k, allow=allow, **opts)
    elapsed = time.perf_counter() - t0
    if args.json:
        payload = {
            "index": index.kind,
            "metric": index.metric,
            "k": args.k,
            "search": opts,
            "seconds": round(elapsed, 6),
            "results": [
                {
                    "query": i,
                    "ids": [int(v) for v in ids[i] if v >= 0],
                    "distances": [
                        float(d) for v, d in zip(ids[i], dists[i], strict=True) if v >= 0
                    ],
                }
                for i in range(ids.shape[0])
            ],
        }
        _emit(json.dumps(payload, indent=2) + "\n", args.output)
        return EXIT_OK
    lines = []
    for i in range(ids.shape[0]):
        pairs = " ".join(
            f"{int(v)}:{float(d):.6g}" for v, d in zip(ids[i], dists[i], strict=True) if v >= 0
        )
        lines.append(f"query {i}: {pairs or '(no results)'}")
    lines.append(
        f"{ids.shape[0]} queries in {elapsed * 1e3:.1f} ms "
        f"({ids.shape[0] / max(elapsed, 1e-9):,.0f} per second)"
    )
    _emit("\n".join(lines) + "\n", args.output)
    return EXIT_OK


def cmd_info(args: argparse.Namespace) -> int:
    desc = storage.describe_index_file(args.index)
    index = load_index(args.index)
    memory = index.memory()
    payload = {
        "path": args.index,
        "type": index.kind,
        "dim": index.dim,
        "metric": index.metric,
        "live_vectors": len(index),
        "tombstoned": index.n_deleted,
        "params": desc["meta"].get("params", {}),
        "build_seconds": index.build_seconds,
        "file_bytes": desc["file_bytes"],
        "sections": desc["sections"],
        "memory_bytes": memory,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return EXIT_OK
    n = max(1, index.n_slots)
    print(f"{args.index}: {index.kind} index, format version {storage.FORMAT_VERSION}")
    print(f"vectors: {len(index):,} live, {index.n_deleted:,} tombstoned, dimension {index.dim}")
    print(f"metric: {index.metric}")
    params = ", ".join(f"{k}={v}" for k, v in payload["params"].items())
    print(f"parameters: {params or '(none)'}")
    print(f"build time recorded: {index.build_seconds:.1f} s")
    print(f"file size: {desc['file_bytes']:,} bytes ({desc['file_bytes'] / n:.1f} per vector)")
    print("sections (name, type, shape, bytes, crc32):")
    for s in desc["sections"]:
        shape = "x".join(str(v) for v in s["shape"])
        print(f"  {s['name']:<14} {s['dtype']:<8} {shape:<16} {s['bytes']:>14,}  {s['crc32']:08x}")
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    problems: list[str] = []
    stats: dict[str, Any] = {}
    try:
        index = load_index(args.index)
        result = index.check(deep=True)
        problems, stats = list(result["errors"]), result["stats"]
        if args.min_reachable is not None and "reachable_per_layer" in stats and not problems:
            share = stats["reachable_per_layer"][0] / max(1, stats["vectors"])
            if share < args.min_reachable:
                problems.append(
                    f"only {share:.4%} of nodes are reachable from the entry point on layer 0 "
                    f"(required {args.min_reachable:.4%})"
                )
    except CorruptIndexError as exc:
        problems = [str(exc)]
    if args.json:
        print(json.dumps({"path": args.index, "ok": not problems, "problems": problems,
                          "stats": stats}, indent=2))  # fmt: skip
    else:
        for key, value in stats.items():
            print(f"{key}: {value}")
        for problem in problems:
            print(f"PROBLEM: {problem}")
        print("OK: checksums and structure are valid" if not problems else "FAILED")
    return EXIT_FAILED if problems else EXIT_OK


def cmd_gt(args: argparse.Namespace) -> int:
    base = vecio.read_vectors(args.base, args.limit)
    queries = vecio.read_vectors(args.queries, args.queries_limit)
    if queries.shape[1] != base.shape[1]:
        raise DataError(
            f"base vectors have {base.shape[1]} dimensions but queries have {queries.shape[1]}"
        )
    if args.k > base.shape[0]:
        raise UsageError(f"k={args.k} is larger than the number of base vectors")
    t0 = time.perf_counter()
    ids, _ = exact_knn(
        base, queries, args.k, args.metric, progress=bench._progress(_log(args), "ground truth")
    )
    vecio.write_array(args.output, ids.astype(np.int32))
    print(
        f"wrote exact {args.k} nearest neighbours of {queries.shape[0]:,} queries over "
        f"{base.shape[0]:,} vectors to {args.output} ({time.perf_counter() - t0:.1f} s)"
    )
    return EXIT_OK


def cmd_bench(args: argparse.Namespace) -> int:
    base = vecio.read_vectors(args.base, args.limit)
    queries = vecio.read_vectors(args.queries, args.queries_limit)
    truth = None
    if args.gt:
        truth = vecio.read_array(args.gt, args.queries_limit)
        if truth.dtype.kind not in "iu":
            raise DataError(f"{args.gt}: ground truth must hold whole-number row ids")
        if args.limit is not None and truth.size and int(truth.max()) >= base.shape[0]:
            raise UsageError(
                "--gt was computed for more base vectors than --limit keeps; "
                "drop --gt to compute the truth for the subset"
            )
    if args.index_dir:
        try:
            os.makedirs(args.index_dir, exist_ok=True)
        except OSError as exc:
            raise DataError(f"cannot create {args.index_dir}: {exc.strerror or exc}") from None
    report = bench.run_bench(
        base,
        queries,
        truth,
        metric=args.metric,
        k=args.k,
        kinds=args.index,
        build=_build_params(args),
        ef=args.ef,
        nprobe=args.nprobe,
        rerank=args.rerank,
        repeat=args.repeat,
        index_dir=args.index_dir,
        measure_heap=not args.no_heap,
        log=_log(args),
    )
    if args.format == "json":
        text = json.dumps(report, indent=2) + "\n"
    else:
        text = bench.format_report(report, markdown=args.format == "md")
    _emit(text, args.output)
    if args.min_recall is not None:
        low = {k: v for k, v in bench.best_recalls(report).items() if v < args.min_recall}
        if low:
            worst = ", ".join(f"{k} {v:.4f}" for k, v in low.items())
            print(
                f"annlite: recall gate failed: best recall below {args.min_recall}: {worst}",
                file=sys.stderr,
            )
            return EXIT_FAILED
    return EXIT_OK


def cmd_mutants(args: argparse.Namespace) -> int:
    from annlite import selfcheck

    report = selfcheck.run_mutants(log=_log(args))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(selfcheck.format_mutants(report))
    return EXIT_OK if report["ok"] else EXIT_FAILED


# -------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annlite",
        description="Approximate nearest-neighbour vector search: HNSW, IVF-Flat, IVF-PQ "
        "and exact search, with a checksummed index file.",
    )
    parser.add_argument("--version", action="version", version=f"annlite {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True
    quiet = argparse.ArgumentParser(add_help=False)
    quiet.add_argument("--quiet", action="store_true", help="no progress messages on stderr")

    p = sub.add_parser("build", parents=[quiet], help="build an index from a vectors file")
    p.add_argument("vectors", help=".fvecs, .bvecs or .npy file")
    p.add_argument("-o", "--output", required=True, help="index file to write")
    p.add_argument("--type", choices=bench.KINDS, default="hnsw")
    p.add_argument("--limit", type=_int_in(1), help="use only the first N vectors")
    p.add_argument("--ids", help="file of ids, one per vector (default 0, 1, 2, ...)")
    p.add_argument(
        "--store-vectors",
        action="store_true",
        help="ivfpq: also keep raw vectors so queries can use --rerank",
    )
    _add_build_flags(p)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("add", parents=[quiet], help="add vectors to an existing index")
    p.add_argument("index")
    p.add_argument("vectors")
    p.add_argument("--ids", help="file of ids, one per vector")
    p.add_argument("--limit", type=_int_in(1))
    p.add_argument("-o", "--output", help="write here instead of replacing the index")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("delete", help="tombstone vectors by id")
    p.add_argument("index")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids", help="comma-separated ids")
    which.add_argument("--ids-file", help="file of ids")
    p.add_argument("--missing-ok", action="store_true", help="ignore ids that are not present")
    p.add_argument("-o", "--output", help="write here instead of replacing the index")
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("compact", help="rewrite an index without its tombstoned vectors")
    p.add_argument("index")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_compact)

    p = sub.add_parser("query", help="search an index")
    p.add_argument("index")
    p.add_argument("queries", help=".fvecs, .bvecs or .npy file of query vectors")
    p.add_argument("-k", type=_int_in(1, 10_000), default=10)
    p.add_argument("--ef", type=_int_in(1, 1_000_000), help="hnsw: search breadth")
    p.add_argument("--nprobe", type=_int_in(1, 1 << 20), help="ivf/ivfpq: cells to scan")
    p.add_argument(
        "--rerank", type=_int_in(0, 10_000), help="ivfpq: re-score the best RERANK*k exactly"
    )
    filt = p.add_mutually_exclusive_group()
    filt.add_argument("--allow", help="file of ids; only these may be returned")
    filt.add_argument("--allow-range", type=_id_range, help="START:END; only ids in this range")
    p.add_argument("--limit", type=_int_in(1), help="use only the first N queries")
    p.add_argument("--json", action="store_true")
    p.add_argument("-o", "--output", help="write results to a file ('-' for stdout)")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("info", help="show index type, parameters, sections and size")
    p.add_argument("index")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("verify", help="re-check every checksum and structural invariant")
    p.add_argument("index")
    p.add_argument(
        "--min-reachable",
        type=_fraction,
        help="hnsw: fail unless this share of nodes is reachable from the entry point",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("gt", parents=[quiet], help="compute exact nearest neighbours")
    p.add_argument("base")
    p.add_argument("queries")
    p.add_argument("-o", "--output", required=True, help=".ivecs or .npy file to write")
    p.add_argument("-k", type=_int_in(1, 10_000), default=100)
    p.add_argument("--metric", choices=METRICS, default="l2")
    p.add_argument("--limit", type=_int_in(1), help="use only the first N base vectors")
    p.add_argument("--queries-limit", type=_int_in(1), help="use only the first N queries")
    p.set_defaults(func=cmd_gt)

    p = sub.add_parser(
        "bench", parents=[quiet], help="recall@k versus queries per second for each index"
    )
    p.add_argument("base", help="base vectors")
    p.add_argument("queries", help="query vectors")
    p.add_argument("--gt", help="ground-truth row ids (.ivecs or .npy); computed if absent")
    p.add_argument("--index", type=_kind_list, default=bench.KINDS, help="flat,hnsw,ivf,ivfpq")
    p.add_argument("-k", type=_int_in(1, 1000), default=10)
    p.add_argument("--limit", type=_int_in(1), help="use only the first N base vectors")
    p.add_argument("--queries-limit", type=_int_in(1), help="use only the first N queries")
    p.add_argument("--ef", type=_int_list(1), default=(10, 20, 40, 80, 160, 320))
    p.add_argument("--nprobe", type=_int_list(1), default=(1, 2, 4, 8, 16, 32, 64))
    p.add_argument("--rerank", type=_int_list(0), default=(0, 10))
    p.add_argument("--repeat", type=_int_in(1, 100), default=1, help="timing runs (median kept)")
    p.add_argument("--index-dir", help="folder for built indexes; reused on the next run")
    p.add_argument("--no-heap", action="store_true", help="skip the heap-after-load measurement")
    p.add_argument("--min-recall", type=_fraction, help="exit 1 if any index stays below this")
    p.add_argument("--format", choices=("text", "md", "json"), default="text")
    p.add_argument("-o", "--output", help="write the report to a file ('-' for stdout)")
    _add_build_flags(p)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser(
        "mutants", parents=[quiet], help="switch on each planted bug; the checks must catch it"
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_mutants)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CorruptIndexError as exc:
        print(f"annlite: corrupt index: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except (UsageError, DataError) as exc:
        print(f"annlite: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except AnnliteError as exc:
        print(f"annlite: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except MemoryError:
        print("annlite: error: not enough memory for this input", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("annlite: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
