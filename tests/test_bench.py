import json

import numpy as np
import pytest

from annlite import DataError, UsageError, bench
from annlite.flat import exact_knn


@pytest.fixture(scope="module")
def report(small, sift_queries):
    return bench.run_bench(
        small,
        sift_queries[:40],
        None,
        build={"M": 8, "ef_construction": 60, "nlist": 16, "pq_m": 16, "train_iters": 5},
        ef=(10, 80),
        nprobe=(1, 16, 99),
        rerank=(0, 8),
    )


def _rows(report, kind):
    return [r for r in report["results"] if r["index"] == kind]


def test_report_has_a_row_per_index_and_setting(report):
    assert report["base_vectors"] == 2000 and report["queries"] == 40 and report["k"] == 10
    assert len(_rows(report, "flat")) == 1 and len(_rows(report, "hnsw")) == 2
    assert [r["search"]["nprobe"] for r in _rows(report, "ivf")] == [1, 16]  # 99 clamps to 16
    assert len(_rows(report, "ivfpq")) == 4
    assert [i["index"] for i in report["indexes"]] == ["flat", "hnsw", "ivf", "ivfpq", "ivfpq"]
    assert all(r["qps"] > 0 and r["p99_ms"] >= r["p50_ms"] > 0 for r in report["results"])
    json.dumps(report)  # everything is plain JSON


def test_recall_numbers_make_sense(report):
    assert _rows(report, "flat")[0]["recall@10"] == 1.0
    hnsw = _rows(report, "hnsw")
    assert hnsw[0]["recall@10"] <= hnsw[1]["recall@10"] and hnsw[1]["recall@10"] >= 0.97
    ivf = _rows(report, "ivf")
    assert ivf[0]["recall@10"] < ivf[1]["recall@10"] == 1.0
    pq = _rows(report, "ivfpq")
    plain = [r for r in pq if "rerank" not in r["search"]]
    reranked = [r for r in pq if r["search"].get("rerank")]
    assert max(r["recall@10"] for r in plain) < max(r["recall@10"] for r in reranked)
    assert bench.best_recalls(report)["ivf"] == 1.0


def test_memory_numbers_are_measured_not_guessed(report):
    by = {(i["index"], i["build"].get("store_vectors")): i for i in report["indexes"]}
    assert by[("flat", None)]["bytes_per_vector"] == pytest.approx(512, abs=1)
    assert by[("hnsw", None)]["memory"]["links0"] == 2000 * 16 * 4
    small_pq, big_pq = by[("ivfpq", False)], by[("ivfpq", True)]
    assert small_pq["memory"]["list_codes"] == 2000 * 16
    assert big_pq["file_bytes"] - small_pq["file_bytes"] == pytest.approx(2000 * 512, abs=128)
    assert small_pq["bytes_per_vector"] < 0.25 * by[("flat", None)]["bytes_per_vector"]
    for info in report["indexes"]:
        assert info["heap_bytes_after_load"] >= info["file_bytes"] * 0.9
        assert info["build_seconds"] >= 0
    assert by[("hnsw", None)]["graph"]["nodes_per_layer"][0] == 2000


def test_text_and_markdown_reports(report):
    text = bench.format_report(report)
    assert "recall@10" in text and "QPS" in text and "file bytes/vector" in text
    assert "one query at a time on one Python thread" in text
    assert "hnsw graph:" in text and "nprobe=16 rerank=8" in text
    md = bench.format_report(report, markdown=True)
    assert md.count("\n|---|") == 2 and "| flat |" in md


def test_index_dir_caches_builds_and_detects_other_data(small, sift_queries, tmp_path):
    kwargs = dict(kinds=("ivf",), build={"nlist": 8, "train_iters": 3}, nprobe=(8,),
                  index_dir=str(tmp_path), measure_heap=False)  # fmt: skip
    logs: list[str] = []
    first = bench.run_bench(small[:500], sift_queries[:10], None, log=logs.append, **kwargs)
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name == "ivf-l2-n500-nlist8-seed0-train_iters3.ann"
    assert any("building" in line for line in logs)
    logs.clear()
    second = bench.run_bench(small[:500], sift_queries[:10], None, log=logs.append, **kwargs)
    assert any("loaded" in line for line in logs) and not any("building" in x for x in logs)
    assert first["results"][0]["recall@10"] == second["results"][0]["recall@10"] == 1.0
    assert second["indexes"][0]["build_seconds"] == first["indexes"][0]["build_seconds"]
    files[0].rename(tmp_path / "ivf-l2-n400-nlist8-seed0-train_iters3.ann")
    with pytest.raises(DataError, match="built from different data"):
        bench.run_bench(small[:400], sift_queries[:10], None, **kwargs)


def test_supplied_ground_truth_is_used_and_validated(small, sift_queries):
    truth, _ = exact_knn(small[:300], sift_queries[:10], 10)
    kwargs = dict(kinds=("flat",), measure_heap=False)
    ok = bench.run_bench(small[:300], sift_queries[:10], truth, **kwargs)
    assert ok["results"][0]["recall@10"] == 1.0
    # A truth file whose 10th column is really the nearest neighbour makes the
    # bar "as close as the nearest": only one of ten results can clear it.
    strict = np.repeat(truth[:, :1], 10, axis=1)
    out = bench.run_bench(small[:300], sift_queries[:10], strict, **kwargs)
    assert out["results"][0]["recall@10"] == pytest.approx(0.1, abs=0.02)
    with pytest.raises(DataError, match="covers 5 queries"):
        bench.run_bench(small[:300], sift_queries[:10], truth[:5], **kwargs)
    with pytest.raises(DataError, match="outside the base vectors"):
        bench.run_bench(small[:300], sift_queries[:10], truth + 1000, **kwargs)
    with pytest.raises(DataError, match="dimensions"):
        bench.run_bench(small[:300], sift_queries[:10, :64], None, **kwargs)
    with pytest.raises(UsageError, match="larger than the number of base vectors"):
        bench.run_bench(small[:5], sift_queries[:10], None, k=10, **kwargs)


def test_cosine_benchmark_runs(small, sift_queries):
    out = bench.run_bench(
        small[:600], sift_queries[:15], None, metric="cosine", kinds=("flat", "hnsw"),
        build={"M": 8, "ef_construction": 40}, ef=(100,), measure_heap=False,
    )  # fmt: skip
    assert out["results"][0]["recall@10"] == 1.0 and out["results"][1]["recall@10"] >= 0.95


def test_defaults():
    assert bench.default_pq_m(128) == 16 and bench.default_pq_m(100) == 10
    assert bench.default_pq_m(7) == 1 and bench.default_pq_m(784) == 98
    assert bench.default_nlist(1_000_000) == 1000 and bench.default_nlist(1) == 1
    with pytest.raises(UsageError, match="unknown index type"):
        bench.build_index("btree", np.zeros((4, 2), dtype=np.float32), "l2", {})
