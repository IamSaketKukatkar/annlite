import numpy as np
import pytest

from annlite import ProductQuantizer, UsageError
from annlite.kmeans import assign, kmeans


def test_kmeans_puts_a_centroid_on_every_well_separated_cluster():
    # More centroids than clusters: random starting points can then miss a
    # cluster only with small probability (with k equal to the number of
    # clusters, Lloyd's algorithm from a random start usually gets stuck).
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [50, 0], [0, 50], [50, 50]], dtype=np.float32)
    x = (centres[rng.integers(0, 4, 800)] + rng.normal(0, 1, (800, 2))).astype(np.float32)
    got = kmeans(x, 16, iters=25, seed=3)
    for c in centres:
        assert np.abs(got - c).sum(axis=1).min() < 2.5
    assert ((x - got[assign(x, got)]) ** 2).sum(axis=1).mean() < 2.5


def test_kmeans_never_increases_the_error_on_real_data(small):
    def error(c):
        return float(((small - c[assign(small, c)]) ** 2).sum())

    errors = [error(kmeans(small, 16, iters=i, seed=2)) for i in (1, 3, 10)]
    assert errors[0] >= errors[1] >= errors[2]
    assert errors[2] < float(((small - small.mean(axis=0)) ** 2).sum())


def test_kmeans_is_deterministic_for_a_seed(small):
    assert np.array_equal(kmeans(small, 8, seed=5), kmeans(small, 8, seed=5))
    assert not np.array_equal(kmeans(small, 8, seed=5), kmeans(small, 8, seed=6))


def test_assign_matches_argmin_of_true_distances(small):
    c = kmeans(small, 10, iters=3, seed=1)
    d = ((small[:, None, :].astype(np.float64) - c[None, :, :]) ** 2).sum(axis=2)
    assert np.array_equal(assign(small, c), d.argmin(axis=1))


def test_empty_clusters_are_refilled_with_finite_centroids():
    points = np.repeat(np.eye(3, 6, dtype=np.float32), 50, axis=0)
    c = kmeans(points, 12, iters=6, seed=0)
    assert c.shape == (12, 6) and np.isfinite(c).all()
    # every input point still has a centroid practically on top of it
    assert ((points - c[assign(points, c)]) ** 2).sum(axis=1).max() < 1e-3


def test_k_equal_to_n_and_k_one(small):
    c = kmeans(small[:20], 20, iters=2, seed=0)
    assert np.allclose(np.sort(c, axis=0), np.sort(small[:20], axis=0))
    assert np.allclose(kmeans(small[:50], 1, seed=0)[0], small[:50].mean(axis=0), atol=1e-3)


def test_kmeans_rejects_too_few_points(small):
    with pytest.raises(UsageError, match="cannot train 30 clusters from only 10"):
        kmeans(small[:10], 30)
    with pytest.raises(UsageError):
        kmeans(small[:10], 0)


@pytest.fixture(scope="module")
def pq(small):
    q = ProductQuantizer(128, 16)
    q.train(small, iters=8, seed=0)
    return q


def test_pq_shapes_and_code_range(pq, small):
    assert pq.codebooks.shape == (16, 256, 8)
    codes = pq.encode(small[:100])
    assert codes.shape == (100, 16) and codes.dtype == np.uint8
    assert pq.decode(codes).shape == (100, 128)


def test_pq_encode_picks_the_nearest_codeword(pq, small):
    codes = pq.encode(small[:50])
    for j in (0, 7, 15):
        sub = small[:50, j * 8 : (j + 1) * 8].astype(np.float64)
        d = ((sub[:, None, :] - pq.codebooks[j][None, :, :]) ** 2).sum(axis=2)
        assert np.allclose(d[np.arange(50), codes[:, j]], d.min(axis=1), rtol=1e-6)


def test_pq_reconstruction_beats_the_mean_by_a_wide_margin(pq, small):
    err = ((small - pq.decode(pq.encode(small))) ** 2).sum(axis=1).mean()
    spread = ((small - small.mean(axis=0)) ** 2).sum(axis=1).mean()
    assert err < 0.4 * spread


def test_adc_table_distance_equals_distance_to_decoded_vector(pq, small, sift_queries):
    codes = pq.encode(small[:200])
    decoded = pq.decode(codes)
    for q in sift_queries[:5]:
        l2 = pq.adc(pq.table_l2(q), codes)
        assert np.allclose(l2, ((decoded - q) ** 2).sum(axis=1), rtol=1e-4)
        ip = pq.adc(pq.table_ip(q), codes)
        assert np.allclose(ip, -(decoded @ q), rtol=1e-4, atol=1e-2)


def test_pq_bits_below_eight(small):
    q = ProductQuantizer(128, 8, bits=4)
    q.train(small[:500], iters=4)
    assert q.codebooks.shape == (8, 16, 16)
    assert int(q.encode(small[:100]).max()) < 16


@pytest.mark.parametrize(
    "dim,m,bits,message",
    [
        (128, 7, 8, "cannot be cut into 7 equal parts"),
        (128, 0, 8, "pq_m must divide"),
        (128, 16, 9, "between 1 and 8"),
        (128, 16, 0, "between 1 and 8"),
        (128, 2.5, 8, "whole number"),
    ],
)
def test_pq_rejects_bad_parameters(dim, m, bits, message):
    with pytest.raises(UsageError, match=message):
        ProductQuantizer(dim, m, bits)


def test_pq_needs_enough_training_vectors(small):
    with pytest.raises(UsageError, match="at least 256 training vectors"):
        ProductQuantizer(128, 16).train(small[:100])
