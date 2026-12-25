import numpy as np
import pytest

from annlite import IVFFlatIndex, IVFPQIndex, UsageError, load_index
from annlite.bench import recall_at_k
from annlite.flat import exact_knn
from tests.conftest import NLIST


@pytest.fixture(scope="module")
def truth(small, sift_queries):
    return exact_knn(small, sift_queries, 10)


def test_ivf_with_all_cells_probed_is_exact(built, sift_queries, truth):
    ids, dists = built["ivf"].search(sift_queries, 10, nprobe=NLIST)
    assert np.array_equal(ids, truth[0]) and np.array_equal(dists, truth[1])


def test_ivf_recall_grows_with_nprobe(built, small, sift_queries, truth):
    recalls = []
    for nprobe in (1, 4, 16, NLIST):
        found, _ = built["ivf"].search(sift_queries, 10, nprobe=nprobe)
        recalls.append(recall_at_k("l2", small, sift_queries, found, truth[0], 10))
    assert recalls == sorted(recalls) and recalls[0] < 0.9 and recalls[-1] == 1.0


def test_probing_one_cell_only_returns_vectors_of_that_cell(built, small, sift_queries):
    index = built["ivf"]
    from annlite.kmeans import assign

    cells = assign(sift_queries, index._centroids)
    found, _ = index.search(sift_queries, 10, nprobe=1)
    for i in range(len(sift_queries)):
        got = found[i][found[i] >= 0]
        assert (index._assign[got] == cells[i]).all()


def test_nprobe_above_nlist_is_clamped_and_default_exists(built, sift_queries, truth):
    ids, _ = built["ivf"].search(sift_queries, 10, nprobe=10_000)
    assert np.array_equal(ids, truth[0])
    assert built["ivf"].search(sift_queries[:2], 3)[0].shape == (2, 3)


def test_lists_partition_the_data(built):
    for kind in ("ivf", "ivfpq"):
        index = built[kind]
        report = index.check()
        assert report["errors"] == []
        slots = np.sort(index._lists.concat("slots"))
        assert np.array_equal(slots, np.arange(2000))
        assert int(index._lists.sizes.sum()) == 2000
        assert report["stats"]["empty_lists"] == 0


def test_must_train_before_add_and_not_after(small):
    index = IVFFlatIndex(128, nlist=8)
    with pytest.raises(UsageError, match="must be trained before"):
        index.add(small[:10])
    with pytest.raises(UsageError, match="needs at least 8 training vectors"):
        index.train(small[:5])
    index.train(small[:100])
    index.add(small[:10])
    with pytest.raises(UsageError, match="before any vectors are added"):
        index.train(small[:100])
    with pytest.raises(UsageError, match="iters must be"):
        IVFFlatIndex(128, nlist=8).train(small[:100], iters=0)


def test_untrained_index_round_trips(tmp_path, small):
    for index in (IVFFlatIndex(128, nlist=8), IVFPQIndex(128, nlist=8, pq_m=8)):
        path = str(tmp_path / "untrained.ann")
        index.save(path)
        loaded = load_index(path)
        assert not loaded.trained and len(loaded) == 0
        loaded.train(small[:600], iters=3)
        loaded.add(small[:50])
        assert loaded.search(small[:1], 1, nprobe=8)[0][0, 0] == 0


def test_incremental_adds_equal_one_bulk_add(small, sift_queries):
    bulk = IVFFlatIndex(128, nlist=16, seed=4)
    bulk.train(small, iters=5)
    bulk.add(small)
    steps = IVFFlatIndex(128, nlist=16, seed=4)
    steps.train(small, iters=5)
    for start in range(0, 2000, 333):
        steps.add(small[start : start + 333])
    a = bulk.search(sift_queries, 10, nprobe=3)
    b = steps.search(sift_queries, 10, nprobe=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert steps.check()["errors"] == []


def test_nlist_one_is_brute_force(small, sift_queries, truth):
    index = IVFFlatIndex(128, nlist=1)
    index.train(small)
    index.add(small)
    assert np.array_equal(index.search(sift_queries, 10, nprobe=1)[0], truth[0])


@pytest.mark.parametrize("bad", [{"nlist": 0}, {"nlist": -2}, {"nlist": 1.5}, {"seed": -1}])
def test_bad_build_parameters(bad):
    with pytest.raises(UsageError, match="must be a whole number from"):
        IVFFlatIndex(8, **bad)


@pytest.mark.parametrize("bad", [{"nprobe": 0}, {"nprobe": 1.5}, {"nprobe": True}, {"ef": 5}])
def test_bad_search_options(built, small, bad):
    with pytest.raises(UsageError):
        built["ivf"].search(small[:1], 3, **bad)


def test_checker_flags_misfiled_vector_and_broken_lists(small):
    index = IVFFlatIndex(128, nlist=8, seed=1)
    index.train(small[:500], iters=5)
    index.add(small[:500])
    assert index.check()["errors"] == []
    # Overwrite a stored vector with one from far away: wrong cell now.
    far = small[np.argmax(((small[:500] - index._centroids[0]) ** 2).sum(axis=1))]
    index._lists.data["vecs"][0][0] = far
    assert "not filed under their nearest centroid" in index.check()["errors"][0]
    index._lists.data["slots"][0][0] = index._lists.data["slots"][1][0]
    assert "more than one list" in index.check()["errors"][0]
    index._centroids[3, 3] = np.nan
    assert "NaN" in index.check()["errors"][0]


# ----------------------------------------------------------------- IVF-PQ


def test_ivfpq_distances_equal_distance_to_reconstruction(built, small, sift_queries):
    index = built["ivfpq"]
    found, dists = index.search(sift_queries[:15], 10, nprobe=NLIST)
    for i in range(15):
        for slot, d in zip(found[i].tolist(), dists[i].tolist(), strict=True):
            want = float(((sift_queries[i] - index.reconstruct(slot)) ** 2).sum())
            assert d == pytest.approx(want, rel=1e-3)


def test_ivfpq_rerank_restores_recall_and_exact_distances(built, small, sift_queries, truth):
    index = built["ivfpq"]
    plain, _ = index.search(sift_queries, 10, nprobe=NLIST)
    better, dists = index.search(sift_queries, 10, nprobe=NLIST, rerank=10)
    r_plain = recall_at_k("l2", small, sift_queries, plain, truth[0], 10)
    r_better = recall_at_k("l2", small, sift_queries, better, truth[0], 10)
    assert 0.4 < r_plain < r_better and r_better >= 0.99
    want = ((small[better[0]] - sift_queries[0]) ** 2).sum(axis=1)
    assert np.array_equal(dists[0], want)


def test_ivfpq_codes_only_index_is_small_and_refuses_rerank(small, tmp_path):
    index = IVFPQIndex(128, nlist=16, pq_m=16, seed=0)
    index.train(small, iters=5)
    index.add(small)
    with pytest.raises(UsageError, match="rerank needs the raw vectors"):
        index.search(small[:1], 3, rerank=4)
    with pytest.raises(UsageError, match="rerank must be"):
        index.search(small[:1], 3, rerank=-1)
    memory = index.memory()
    assert memory["list_codes"] == 2000 * 16 and "raw_vectors" not in memory
    # get() on a codes-only index is the lossy reconstruction, close but not equal
    approx = index.get(0)
    assert not np.array_equal(approx, small[0])
    assert ((approx - small[0]) ** 2).sum() < 0.5 * (small[0] ** 2).sum()
    path = str(tmp_path / "pq.ann")
    index.save(path)
    again = load_index(path)
    assert np.array_equal(again.search(small[:20], 5)[0], index.search(small[:20], 5)[0])


def test_ivfpq_bad_parameters(small):
    with pytest.raises(UsageError, match="cannot be cut into 10 equal parts"):
        IVFPQIndex(128, pq_m=10)
    index = IVFPQIndex(128, nlist=4, pq_m=8)
    with pytest.raises(UsageError, match="at least 256 training vectors"):
        index.train(small[:100])
    assert not index.trained
    with pytest.raises(UsageError, match="must be trained before"):
        index.add(small[:10])


def test_ivfpq_corrupt_code_table_is_refused(small, tmp_path):
    from annlite import CorruptIndexError, storage

    index = IVFPQIndex(128, nlist=4, pq_m=8, pq_bits=4, seed=0)
    index.train(small[:600], iters=3)
    index.add(small[:600])
    path = str(tmp_path / "pq4.ann")
    index.save(path)
    meta, sections = storage.read_index_file(path)
    sections["list_codes"][0, 0] = 200  # only 16 codewords exist
    storage.write_index_file(path, meta, sections)
    with pytest.raises(CorruptIndexError, match="larger than the codebook"):
        load_index(path)
