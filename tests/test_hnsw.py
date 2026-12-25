import math

import numpy as np
import pytest

from annlite import HNSWIndex, UsageError, load_index
from annlite.bench import recall_at_k
from annlite.flat import exact_knn
from annlite.graphcheck import check_hnsw


@pytest.fixture(scope="module")
def big(sift_base):
    """HNSW over all 10,000 siftsmall vectors (about five seconds to build)."""
    index = HNSWIndex(128, M=12, ef_construction=100, seed=0)
    index.add(sift_base)
    return index


def test_recall_against_published_ground_truth(big, sift_base, sift_queries, sift_gt):
    recalls = {}
    for ef in (10, 40, 160):
        found, _ = big.search(sift_queries, 10, ef=ef)
        recalls[ef] = recall_at_k("l2", sift_base, sift_queries, found, sift_gt, 10)
    assert recalls[10] >= 0.85 and recalls[40] >= 0.97 and recalls[160] >= 0.995
    assert recalls[10] <= recalls[40] <= recalls[160], "more search effort never hurts"


def test_graph_invariants_hold_on_real_data(big):
    report = big.check()
    assert report["errors"] == []
    stats = report["stats"]
    assert stats["max_degree_layer0"] <= 24 and stats["max_degree_upper"] <= 12
    assert stats["nodes_per_layer"][0] == 10_000
    assert stats["reachable_per_layer"][0] >= 9_990
    assert stats["reachable_per_layer"][1:] == stats["nodes_per_layer"][1:]


def test_level_distribution_follows_the_paper(big):
    # P(level >= l) = exp(-l / mL) = M^-l, so about n / 12 nodes reach layer 1.
    counts = big.check()["stats"]["nodes_per_layer"]
    assert abs(counts[1] - 10_000 / 12) < 4 * math.sqrt(10_000 / 12)
    assert counts[2] < counts[1] / 4


def test_ef_is_raised_to_k_and_default_is_used(big, sift_queries):
    a, _ = big.search(sift_queries[:5], 50, ef=1)
    b, _ = big.search(sift_queries[:5], 50, ef=50)
    assert np.array_equal(a, b) and (a >= 0).all()
    c, _ = big.search(sift_queries[:5], 10)
    d, _ = big.search(sift_queries[:5], 10, ef=64)
    assert np.array_equal(c, d)


def test_same_seed_same_graph_different_seed_different_levels(small, tmp_path):
    def build(seed):
        index = HNSWIndex(128, M=8, ef_construction=40, seed=seed)
        index.add(small[:500])
        return index

    a, b, c = build(4), build(4), build(5)
    assert np.array_equal(a._links0[:500], b._links0[:500])
    assert np.array_equal(a._levels[:500], b._levels[:500])
    assert not np.array_equal(a._levels[:500], c._levels[:500])
    # ... and therefore a byte-identical file
    pa, pb = str(tmp_path / "a.ann"), str(tmp_path / "b.ann")
    a.build_seconds = b.build_seconds = 0.0
    a.save(pa)
    b.save(pb)
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        assert fa.read() == fb.read()


def test_one_at_a_time_equals_bulk_add(small):
    bulk = HNSWIndex(128, M=8, ef_construction=40)
    bulk.add(small[:300])
    single = HNSWIndex(128, M=8, ef_construction=40)
    for row in small[:300]:
        single.add(row)
    assert single.check()["errors"] == []
    assert np.array_equal(bulk._links0[:300], single._links0[:300])
    assert np.array_equal(bulk._cnt0[:300], single._cnt0[:300])


def test_heuristic_and_simple_selection_both_work(small, sift_queries):
    truth, _ = exact_knn(small, sift_queries, 10)
    for heuristic in (True, False):
        index = HNSWIndex(128, M=8, ef_construction=60, heuristic=heuristic)
        index.add(small)
        assert index.check()["errors"] == []
        found, _ = index.search(sift_queries, 10, ef=100)
        assert recall_at_k("l2", small, sift_queries, found, truth, 10) >= 0.95


def test_heuristic_keeps_links_spread_out():
    # Two tight clusters far apart plus one new point between them, nearer to
    # the left cluster. "Closest M" links only into the left cluster; the
    # heuristic must also keep a link towards the right one.
    left = np.array([[0.0, 0.1 * i] for i in range(6)], dtype=np.float32)
    right = np.array([[10.0, 0.1 * i] for i in range(6)], dtype=np.float32)
    data = np.concatenate([left, right, [[4.0, 0.0]]]).astype(np.float32)
    sides = {}
    for heuristic in (True, False):
        index = HNSWIndex(2, M=4, ef_construction=20, heuristic=heuristic)
        index.add(data)
        links = index._links0[12, : index._cnt0[12]].tolist()
        sides[heuristic] = {"left" if s < 6 else "right" for s in links}
    assert sides[False] == {"left"}
    assert sides[True] == {"left", "right"}


@pytest.mark.parametrize("n", [1, 2, 3, 17])
def test_tiny_indexes(small, n):
    index = HNSWIndex(128, M=4, ef_construction=10)
    index.add(small[:n])
    assert index.check()["errors"] == []
    ids, _ = index.search(small[:n], n, ef=50)
    assert [sorted(row) for row in ids.tolist()] == [list(range(n))] * n


def test_duplicate_vectors_do_not_break_the_graph():
    index = HNSWIndex(4, M=4, ef_construction=20)
    index.add(np.ones((200, 4), dtype=np.float32))
    report = index.check()
    assert report["errors"] == [] and report["stats"]["max_degree_layer0"] <= 8
    ids, dists = index.search(np.ones((1, 4), dtype=np.float32), 10, ef=50)
    assert (ids >= 0).all() and not dists.any() and len(set(ids[0].tolist())) == 10


def test_selective_filter_switches_to_exact_scan(small, sift_queries):
    index = HNSWIndex(128, M=8, ef_construction=40)
    index.add(small)
    allowed = np.arange(0, 2000, 100)  # 1 % of the data
    truth, truth_d = exact_knn(small[allowed], sift_queries[:20], 5)
    found, dists = index.search(sift_queries[:20], 5, allow=allowed)
    assert np.array_equal(found, allowed[truth]) and np.array_equal(dists, truth_d)
    # with the cut-off disabled the graph walk still honours the filter
    walked, _ = index.search(sift_queries[:20], 5, allow=allowed, flat_below=0.0, ef=400)
    assert set(walked.ravel().tolist()) <= set(allowed.tolist()) | {-1}


@pytest.mark.parametrize("bad", [{"ef": 0}, {"ef": 2.5}, {"ef": True}, {"flat_below": 2}])
def test_bad_search_options(small, bad):
    index = HNSWIndex(128, M=4, ef_construction=10)
    index.add(small[:20])
    with pytest.raises(UsageError):
        index.search(small[:1], 3, **bad)


@pytest.mark.parametrize(
    "kwargs",
    [{"M": 1}, {"M": 0}, {"M": 2.5}, {"M": 100_000}, {"ef_construction": 0}, {"seed": -1}],
)
def test_bad_build_parameters(kwargs):
    with pytest.raises(UsageError, match="must be a whole number from"):
        HNSWIndex(8, **kwargs)


def test_ef_construction_is_raised_to_m():
    assert HNSWIndex(8, M=16, ef_construction=4).ef_construction == 16


def test_interrupted_add_rolls_back_to_a_valid_index(small, monkeypatch):
    index = HNSWIndex(128, M=6, ef_construction=30)
    index.add(small[:200])
    before, _ = index.search(small[:20], 3, ef=50)
    real = index._insert
    calls = {"n": 0}

    def flaky(slot):
        calls["n"] += 1
        if calls["n"] == 40:
            raise KeyboardInterrupt
        real(slot)

    monkeypatch.setattr(index, "_insert", flaky)
    with pytest.raises(KeyboardInterrupt):
        index.add(small[200:400])
    monkeypatch.undo()
    assert len(index) == 200 and index.check()["errors"] == []
    after, _ = index.search(small[:20], 3, ef=50)
    assert (after < 200).all() and (after[:, 0] == before[:, 0]).all()
    assert index.add(small[200:210]).tolist() == list(range(200, 210))
    assert index.check()["errors"] == []


# ------------------------------------------------- the checker itself must bite


@pytest.fixture
def graph(small):
    index = HNSWIndex(128, M=6, ef_construction=30, seed=2)
    index.add(small[:400])
    assert check_hnsw(index)["errors"] == []
    return index


def _tall(graph):
    return int(np.flatnonzero(graph._levels[:400] > 0)[0])


def test_checker_flags_degree_above_limit(graph):
    graph._cnt0[5] = graph.M0 + 1
    assert "limit is 12" in check_hnsw(graph)["errors"][0]


def test_checker_flags_out_of_range_link(graph):
    graph._links0[5, 0] = 400
    assert "outside 0..399" in check_hnsw(graph)["errors"][0]
    graph._links0[5, 0] = -1
    assert "outside 0..399" in check_hnsw(graph)["errors"][0]


def test_checker_flags_self_link_and_duplicate(graph):
    keep = int(graph._links0[5, 0])
    graph._links0[5, 0] = 5
    assert "links to itself" in check_hnsw(graph)["errors"][0]
    graph._links0[5, 0] = keep
    graph._links0[5, 1] = keep
    assert "same neighbour twice" in check_hnsw(graph)["errors"][0]


def test_checker_flags_upper_link_to_node_not_on_that_layer(graph):
    ground = int(np.flatnonzero(graph._levels[:400] == 0)[0])
    row = int(graph._up_off[_tall(graph)])
    graph._up_links[row, 0] = ground
    graph._up_cnt[row] = max(1, int(graph._up_cnt[row]))
    assert "does not live on that layer" in " ".join(check_hnsw(graph)["errors"])


def test_checker_flags_wrong_entry_point_and_level_layout(graph):
    ground = int(np.flatnonzero(graph._levels[:400] == 0)[0])
    top = graph._entry
    graph._entry = ground
    assert "entry point is on layer 0" in check_hnsw(graph)["errors"][0]
    graph._entry = 4000
    assert "not a valid slot" in check_hnsw(graph)["errors"][0]
    graph._entry = top
    graph._levels[ground] = 1
    assert "do not match the node levels" in check_hnsw(graph)["errors"][0]


def test_checker_flags_node_without_links_and_reports_unreachable(graph):
    graph._cnt0[9] = 0
    assert "slot 9 has no outgoing links" in check_hnsw(graph)["errors"][0]


def test_checker_counts_unreachable_nodes(graph):
    # Remove every link that points at slot 9: it stays a valid graph by the
    # hard rules but slot 9 can no longer be reached.
    for row in range(400):
        cur = graph._links0[row, : graph._cnt0[row]]
        keep = cur[cur != 9]
        if len(keep) and len(keep) != len(cur):
            graph._links0[row, : len(keep)] = keep
            graph._cnt0[row] = len(keep)
    report = check_hnsw(graph)
    assert report["errors"] == []
    assert report["stats"]["unreachable_layer0"] >= 1
    assert report["stats"]["no_incoming_link_layer0"] >= 1


def test_tampered_graph_with_valid_checksums_is_refused_on_load(graph, tmp_path):
    graph._links0[5, 0] = 5
    path = str(tmp_path / "bad.ann")
    graph.save(path)
    from annlite import CorruptIndexError

    with pytest.raises(CorruptIndexError, match="links to itself"):
        load_index(path)
