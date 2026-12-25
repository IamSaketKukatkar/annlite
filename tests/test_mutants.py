"""The planted bugs: every one must be caught, and the clean code must pass."""

import pytest

from annlite import bugs, selfcheck


def test_clean_battery_passes_on_synthetic_data():
    results = selfcheck.run_battery()
    assert len(results) == 12
    assert [r["check"] for r in results if not r["ok"]] == []


def test_clean_battery_passes_on_real_sift_data(small, sift_queries):
    results = selfcheck.run_battery(small[:800], sift_queries[:40])
    assert [(r["check"], r["detail"]) for r in results if not r["ok"]] == []


EXPECTED = {
    "hnsw_no_backlinks": "hnsw graph invariants",
    "hnsw_stale_entry": "hnsw graph invariants",
    "hnsw_early_stop": "hnsw recall against exact search",
    "tombstone_leak": "deleted ids never returned",
    "filter_after_topk": "filtered search stays inside the filter",
    "ivf_probe_off_by_one": "ivf with nprobe = nlist equals exact search",
    "ivf_wrong_cell": "ivf vectors filed under their nearest centroid",
    "pq_table_shifted": "pq table distance equals distance to decoded vector",
    "pq_encode_farthest": "pq quantization error well below residual energy",
    "kmeans_empty_cells": "k-means survives empty clusters",
    "storage_skip_crc": "save/load round trip and bit flips detected",
}


@pytest.fixture(scope="module")
def report():
    return selfcheck.run_mutants()


def test_every_planted_bug_is_caught_and_switched_off_again(report):
    assert report["clean_ok"]
    assert [m["bug"] for m in report["mutants"] if not m["caught"]] == []
    assert not bugs.ACTIVE


def test_each_bug_is_caught_by_the_check_written_for_it(report):
    assert report["ok"] and report["caught"] == report["total"] == len(bugs.BUGS) == 11
    assert set(EXPECTED) == set(bugs.BUGS)
    for mutant in report["mutants"]:
        assert any(c.startswith(EXPECTED[mutant["bug"]]) for c in mutant["caught_by"]), mutant
    text = selfcheck.format_mutants(report)
    assert "11 of 11 planted bugs caught; clean run passes" in text and "MISSED" not in text


def test_missed_bug_is_reported_as_failure(monkeypatch):
    monkeypatch.setitem(bugs.BUGS, "does_nothing", "a switch no code reads")
    report = selfcheck.run_mutants(names=["does_nothing", "tombstone_leak"])
    assert not report["ok"] and report["caught"] == report["total"] - 1 == 1
    assert "MISSED  does_nothing" in selfcheck.format_mutants(report)


def test_unknown_bug_name_and_nesting():
    with pytest.raises(KeyError):
        with bugs.planted("no_such_bug"):
            pass
    with bugs.planted("tombstone_leak"):
        with bugs.planted("ivf_wrong_cell"):
            assert bugs.on("tombstone_leak") and bugs.on("ivf_wrong_cell")
        assert bugs.on("tombstone_leak") and not bugs.on("ivf_wrong_cell")
    assert not bugs.ACTIVE
