import numpy as np
import pytest

from annlite import FlatIndex, UsageError
from annlite.bench import recall_at_k
from annlite.flat import exact_knn
from tests.conftest import brute


def test_exact_search_reproduces_the_published_ground_truth(sift_base, sift_queries, sift_gt):
    """Differential test against the TEXMEX ground truth file for all 100 queries."""
    index = FlatIndex(128)
    index.add(sift_base)
    ids, dists = index.search(sift_queries, 100)
    # Compare by distance: where two base vectors are equally far from a
    # query, the published file and this code may list them in either order.
    for i in range(100):
        published = ((sift_base[sift_gt[i]] - sift_queries[i]) ** 2).sum(axis=1)
        assert np.array_equal(dists[i], published)
    assert (ids == sift_gt).mean() > 0.99
    assert recall_at_k("l2", sift_base, sift_queries, ids[:, :10], sift_gt, 10) == 1.0


def test_exact_knn_blocked_path_equals_index_search(sift_base, sift_queries):
    a_ids, a_d = exact_knn(sift_base, sift_queries[:30], 10)
    index = FlatIndex(128)
    index.add(sift_base)
    b_ids, b_d = index.search(sift_queries[:30], 10)
    assert np.array_equal(a_ids, b_ids) and np.array_equal(a_d, b_d)


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_matches_independent_float64_reference(metric, small, sift_queries):
    index = FlatIndex(128, metric)
    index.add(small)
    ids, dists = index.search(sift_queries[:20], 10)
    for i in range(20):
        want_ids, want_d = brute(small, sift_queries[i], 10, metric)
        assert np.allclose(dists[i], want_d, rtol=1e-4, atol=1e-4)
        assert len(set(ids[i].tolist()) & set(want_ids.tolist())) >= 9


def test_results_are_sorted_and_ties_break_by_id():
    index = FlatIndex(2)
    index.add(np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [5, 5]], dtype=np.float32))
    ids, dists = index.search(np.zeros((1, 2), dtype=np.float32), 5)
    assert ids.tolist() == [[0, 1, 2, 3, 4]]
    assert dists.tolist() == [[1.0, 1.0, 1.0, 1.0, 50.0]]


def test_duplicates_beyond_the_shortlist_are_all_found():
    index = FlatIndex(3)
    index.add(np.ones((100, 3), dtype=np.float32))
    ids, dists = index.search(np.ones((1, 3), dtype=np.float32), 40)
    assert ids[0].tolist() == list(range(40)) and not dists.any()


def test_k_larger_than_index_pads_with_minus_one(small):
    index = FlatIndex(128)
    index.add(small[:3])
    ids, dists = index.search(small[:1], 5)
    assert ids[0, :3].tolist() == [0, 1, 2] or set(ids[0, :3].tolist()) == {0, 1, 2}
    assert ids[0, 3:].tolist() == [-1, -1] and np.isinf(dists[0, 3:]).all()


def test_empty_index_returns_padding(small):
    ids, dists = FlatIndex(128).search(small[:2], 3)
    assert (ids == -1).all() and np.isinf(dists).all()


def test_exact_knn_validates_inputs(small):
    with pytest.raises(UsageError, match="k must be"):
        exact_knn(small, small[:2], 0)
    with pytest.raises(UsageError, match="shape"):
        exact_knn(small, small[:2, :64], 5)
    with pytest.raises(UsageError, match="metric"):
        exact_knn(small, small[:2], 5, "hamming")


def test_recall_counts_ties_by_distance():
    base = np.array([[0, 0], [1, 0], [0, 1], [9, 9]], dtype=np.float32)
    q = np.zeros((1, 2), dtype=np.float32)
    truth = np.array([[0, 1]])
    # id 2 is exactly as far as id 1, so returning it is not a mistake.
    assert recall_at_k("l2", base, q, np.array([[0, 2]]), truth, 2) == 1.0
    assert recall_at_k("l2", base, q, np.array([[0, 3]]), truth, 2) == 0.5
    assert recall_at_k("l2", base, q, np.array([[0, 0]]), truth, 2) == 0.5
    assert recall_at_k("l2", base, q, np.array([[-1, -1]]), truth, 2) == 0.0
    with pytest.raises(UsageError, match="ground truth has"):
        recall_at_k("l2", base, q, np.array([[0, 1, 2]]), truth, 3)
