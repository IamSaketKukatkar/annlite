"""Behaviour every index type must share: ids, deletes, filters, save/load, errors."""

import numpy as np
import pytest

from annlite import CorruptIndexError, FlatIndex, HNSWIndex, IVFFlatIndex, UsageError, load_index
from annlite.bench import recall_at_k
from annlite.flat import exact_knn
from tests.conftest import KINDS, brute, full, make_index

pytestmark = pytest.mark.parametrize("kind", KINDS)


def test_finds_itself_first(kind, built, small):
    ids, dists = built[kind].search(small[:50], 1, **full(kind))
    assert (ids[:, 0] == np.arange(50)).mean() >= 0.98
    assert (dists[:, 0] == 0).mean() >= 0.98


def test_recall_on_real_queries(kind, built, small, sift_queries):
    truth, _ = exact_knn(small, sift_queries, 10)
    found, dists = built[kind].search(sift_queries, 10, **full(kind))
    recall = recall_at_k("l2", small, sift_queries, found, truth, 10)
    assert recall >= (1.0 if kind in ("flat", "ivf") else 0.97)
    assert (np.diff(dists, axis=1) >= 0).all(), "distances must be ascending"
    assert all(len(set(row)) == 10 for row in found.tolist()), "no duplicate ids"


def test_returned_distances_are_the_true_distances(kind, built, small, sift_queries):
    found, dists = built[kind].search(sift_queries[:20], 5, **full(kind))
    for i in range(20):
        want = ((small[found[i]] - sift_queries[i]) ** 2).sum(axis=1)
        assert np.array_equal(dists[i], want)


def test_single_vector_query_and_list_input(kind, built, small):
    ids, dists = built[kind].search(small[3].tolist(), 2, **full(kind))
    assert ids.shape == (1, 2) and dists.shape == (1, 2) and ids[0, 0] == 3


def test_custom_ids_delete_and_readd(kind, small):
    ids = np.arange(300, dtype=np.int64) * 10 + 1_000_000_000_000
    index = make_index(kind, small[:300], ids=ids)
    assert len(index) == 300 and int(ids[7]) in index and 7 not in index
    found, _ = index.search(small[:5], 1, **full(kind))
    assert found[:, 0].tolist() == ids[:5].tolist()

    assert index.delete(ids[:3]) == 3
    assert len(index) == 297 and index.n_deleted == 3 and int(ids[0]) not in index
    found, _ = index.search(small[:3], 5, **full(kind))
    assert not set(found.ravel().tolist()) & set(ids[:3].tolist())

    # a deleted id may be used again; the new vector is the one found
    index.add(small[1000:1001], ids=[int(ids[0])])
    found, _ = index.search(small[1000:1001], 1, **full(kind))
    assert found[0, 0] == ids[0]
    assert np.array_equal(index.ids(), np.concatenate([ids[3:], ids[:1]]))


def test_auto_ids_continue_after_explicit_ones(kind, small):
    index = make_index(kind, small[:300])
    assert index.add(small[300:302]).tolist() == [300, 301]
    index.add(small[302:303], ids=[5000])
    assert index.add(small[303:304]).tolist() == [5001]


@pytest.mark.parametrize(
    "bad_ids,message",
    [
        ([0], "already in the index"),
        ([7, 7], "got 1 vectors but 2 ids"),
        ([-4], "must not be negative"),
        ([1.5], "whole numbers"),
        ([[900]], "1-D list"),
        (["x"], "whole numbers"),
    ],
)
def test_bad_ids_are_rejected_and_index_is_unchanged(kind, small, bad_ids, message):
    index = make_index(kind, small[:300])
    with pytest.raises(UsageError, match=message):
        index.add(small[300:301], ids=bad_ids)
    with pytest.raises(UsageError, match="unique"):
        index.add(small[300:302], ids=[900, 900])
    assert len(index) == 300 and not index.check()["errors"]


def test_bad_vectors_and_queries_are_rejected(kind, built, small):
    index = built[kind]
    with pytest.raises(UsageError, match=r"shape \(n, 128\)"):
        index.search(small[:2, :64], 3)
    with pytest.raises(UsageError, match="NaN or infinity"):
        index.search(np.full((1, 128), np.nan, dtype=np.float32), 3)
    with pytest.raises(UsageError, match="numeric"):
        index.search(np.array([["a"] * 128]), 3)
    for bad_k in (0, -1, 2.5, True):
        with pytest.raises(UsageError, match="k must be"):
            index.search(small[:1], bad_k)
    with pytest.raises(UsageError, match="does not take the option"):
        index.search(small[:1], 3, banana=1)
    with pytest.raises(UsageError, match=r"shape \(n, 128\)"):
        index.add(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(UsageError, match="NaN or infinity"):
        index.add(np.full((1, 128), np.inf))
    assert index.add(np.empty((0, 128), dtype=np.float32)).size == 0


def test_delete_errors_and_missing_ok(kind, small):
    index = make_index(kind, small[:300])
    with pytest.raises(UsageError, match="id 999 is not in the index"):
        index.delete([999])
    assert index.delete([999, 5], missing_ok=True) == 1
    with pytest.raises(UsageError, match="id 5 is not in the index"):
        index.delete([5])
    assert index.delete([]) == 0
    assert index.delete([6, 6, 6]) == 1
    with pytest.raises(UsageError, match="id 5 is not in the index"):
        index.get(5)


def test_delete_everything_then_search_and_add(kind, small):
    index = make_index(kind, small[:300])
    index.delete(np.arange(300))
    ids, dists = index.search(small[:2], 4, **full(kind))
    assert len(index) == 0 and (ids == -1).all() and np.isinf(dists).all()
    new = index.add(small[300:310])
    found, _ = index.search(small[300:310], 1, **full(kind))
    assert found[:, 0].tolist() == new.tolist()
    assert not index.check()["errors"]


def test_deleted_vectors_never_come_back(kind, small, sift_queries):
    index = make_index(kind, small)
    rng = np.random.default_rng(3)
    gone = rng.choice(2000, size=600, replace=False)
    index.delete(gone)
    alive = np.setdiff1d(np.arange(2000), gone)
    truth, _ = exact_knn(small[alive], sift_queries, 10)
    found, _ = index.search(sift_queries, 10, **full(kind))
    assert not set(found.ravel().tolist()) & set(gone.tolist())
    recall = recall_at_k("l2", small, sift_queries, found, alive[truth], 10)
    assert recall >= (1.0 if kind in ("flat", "ivf") else 0.95)


@pytest.mark.parametrize("share", [0.5, 0.05, 0.005])
def test_filtered_search_by_id_list(kind, built, small, sift_queries, share):
    rng = np.random.default_rng(int(share * 1000))
    allowed = np.sort(rng.choice(2000, size=int(2000 * share), replace=False))
    truth, _ = exact_knn(small[allowed], sift_queries, 10)
    found, _ = built[kind].search(sift_queries, 10, allow=allowed, **full(kind))
    assert set(found.ravel().tolist()) <= set(allowed.tolist())
    assert (found >= 0).all(), "enough vectors pass the filter to fill k"
    recall = recall_at_k("l2", small, sift_queries, found, allowed[truth], 10)
    assert recall >= (1.0 if kind in ("flat", "ivf") else 0.95)


def test_filter_as_function_set_and_range(kind, built, small):
    index = built[kind]
    even, _ = index.search(small[:10], 5, allow=lambda ids: ids % 2 == 0, **full(kind))
    assert (even % 2 == 0).all()
    assert index.search(small[:1], 3, allow={11, 12, 13}, **full(kind))[0].tolist()[0] in (
        [11, 12, 13], [11, 13, 12], [12, 11, 13], [12, 13, 11], [13, 11, 12], [13, 12, 11]
    )  # fmt: skip
    ranged, _ = index.search(small[:4], 5, allow=range(100, 200), **full(kind))
    assert ((ranged >= 100) & (ranged < 200)).all()


def test_filter_smaller_than_k_and_empty_and_unknown_ids(kind, built, small):
    index = built[kind]
    ids, dists = index.search(small[:1], 5, allow=[4, 9, 10**12], **full(kind))
    assert sorted(ids[0, :2].tolist()) == [4, 9] and ids[0, 2:].tolist() == [-1] * 3
    assert np.isinf(dists[0, 2:]).all()
    ids, _ = index.search(small[:1], 5, allow=[], **full(kind))
    assert (ids == -1).all()


def test_bad_filters_are_rejected(kind, built, small):
    index = built[kind]
    with pytest.raises(UsageError, match="one True/False per id"):
        index.search(small[:1], 3, allow=lambda ids: ids[:5] > 0)
    with pytest.raises(UsageError, match="one True/False per id"):
        index.search(small[:1], 3, allow=lambda ids: ids)
    with pytest.raises(UsageError, match="whole-number ids"):
        index.search(small[:1], 3, allow=[1.5])


def test_filter_respects_tombstones(kind, small):
    index = make_index(kind, small[:400])
    index.delete([10, 11])
    found, _ = index.search(small[10:11], 3, allow=[10, 11, 12, 13], **full(kind))
    assert sorted(v for v in found[0].tolist() if v >= 0) == [12, 13]


def test_save_load_round_trip_gives_identical_answers(kind, built, small, sift_queries, tmp_path):
    path = str(tmp_path / f"{kind}.ann")
    size = built[kind].save(path)
    loaded = load_index(path)
    assert type(loaded) is type(built[kind]) and len(loaded) == 2000 and size > 0
    a = built[kind].search(sift_queries, 10, **full(kind))
    b = loaded.search(sift_queries, 10, **full(kind))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not loaded.check()["errors"]
    assert loaded.build_seconds == pytest.approx(built[kind].build_seconds, abs=1e-3)


def test_state_survives_save_load_then_keeps_working(kind, small, tmp_path):
    ids = np.arange(400, dtype=np.int64) + 7_000
    index = make_index(kind, small[:400], ids=ids)
    index.delete(ids[100:150])
    path = str(tmp_path / "state.ann")
    index.save(path)
    loaded = load_index(path)
    assert len(loaded) == 350 and loaded.n_deleted == 50
    assert np.array_equal(loaded.ids(), index.ids())
    # adding after a reload behaves exactly like adding without one
    for idx in (index, loaded):
        assert idx.add(small[400:420]).tolist() == list(range(7400, 7420))
    a = index.search(small[:60], 5, **full(kind))
    b = loaded.search(small[:60], 5, **full(kind))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not loaded.check()["errors"]


def test_empty_index_can_be_saved_and_loaded(kind, small, tmp_path):
    index = make_index(kind, small[:0]) if kind in ("flat", "hnsw") else make_index(kind, small)
    if kind in ("ivf", "ivfpq"):
        index.delete(np.arange(2000))
        index = index.compact()
    path = str(tmp_path / "empty.ann")
    index.save(path)
    loaded = load_index(path)
    assert len(loaded) == 0 and (loaded.search(small[:1], 3)[0] == -1).all()
    first = int(loaded.add(small[:5])[0])
    assert first == (0 if kind in ("flat", "hnsw") else 2000), "ids are never reused"
    assert loaded.search(small[:1], 1, **full(kind))[0][0, 0] == first


def test_compact_drops_tombstones_and_keeps_ids(kind, small, sift_queries):
    ids = np.arange(600, dtype=np.int64) * 3
    index = make_index(kind, small[:600], ids=ids)
    index.delete(ids[::4])
    packed = index.compact()
    assert len(packed) == 450 and packed.n_deleted == 0 and packed.n_slots == 450
    assert np.array_equal(packed.ids(), index.ids())
    assert not packed.check()["errors"]
    a, _ = index.search(sift_queries, 10, **full(kind))
    b, _ = packed.search(sift_queries, 10, **full(kind))
    if kind in ("flat", "ivf"):
        assert np.array_equal(a, b)
    else:
        same = [len(set(x) & set(y)) for x, y in zip(a.tolist(), b.tolist(), strict=True)]
        assert np.mean(same) >= 9.5
    # ids handed out later do not collide with ids used before the compaction
    assert packed.add(small[600:601]).tolist() == [int(ids[-1]) + 1]


def test_get_returns_the_stored_vector(kind, built, small):
    assert np.array_equal(built[kind].get(42), small[42])


@pytest.mark.parametrize("metric", ["cosine", "ip"])
def test_other_metrics_agree_with_reference(kind, metric, small, sift_queries):
    index = make_index(kind, small[:800], metric)
    found, dists = index.search(sift_queries[:25], 10, **full(kind))
    hits = 0
    for i in range(25):
        want_ids, want_d = brute(small[:800], sift_queries[i], 10, metric)
        hits += len(set(found[i].tolist()) & set(want_ids.tolist()))
        if kind in ("flat", "ivf"):
            assert np.allclose(dists[i], want_d, rtol=1e-4, atol=1e-4)
    assert hits / 250 >= (0.99 if kind in ("flat", "ivf") else 0.9)


def test_memory_report_matches_file_sections(kind, built, tmp_path):
    path = str(tmp_path / "m.ann")
    size = built[kind].save(path)
    memory = built[kind].memory()
    stored = sum(v for name, v in memory.items() if "rebuilt on load" not in name)
    assert stored <= size < stored + 4096
    assert all(v >= 0 for v in memory.values())


def test_load_rejects_file_with_wrong_structure(kind, built, tmp_path):
    from annlite import storage

    path = str(tmp_path / "x.ann")
    built[kind].save(path)
    meta, sections = storage.read_index_file(path)
    # Valid checksums, wrong content: the structural checks must still refuse it.
    meta["n_slots"] = 1999
    storage.write_index_file(path, meta, sections)
    with pytest.raises(CorruptIndexError):
        load_index(path)
    meta["n_slots"] = 2000
    meta["kind"] = "btree"
    storage.write_index_file(path, meta, sections)
    with pytest.raises(CorruptIndexError, match="unknown index type"):
        load_index(path)
    meta["kind"] = kind
    meta["dim"] = "wide"
    storage.write_index_file(path, meta, sections)
    with pytest.raises(CorruptIndexError):
        load_index(path)
    del meta["dim"]
    storage.write_index_file(path, meta, sections)
    with pytest.raises(CorruptIndexError):
        load_index(path)


def test_constructor_rejects_bad_dim_and_metric(kind):
    cls = {"flat": FlatIndex, "hnsw": HNSWIndex, "ivf": IVFFlatIndex}.get(kind, FlatIndex)
    for dim in (0, -3, 1.5, True, 10**9):
        with pytest.raises(UsageError, match="dim must be"):
            cls(dim)
    with pytest.raises(UsageError, match="metric must be one of"):
        cls(8, "hamming")
