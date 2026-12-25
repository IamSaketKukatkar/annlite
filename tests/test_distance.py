import numpy as np
import pytest

from annlite import UsageError, distance


def test_metric_names_are_validated():
    assert distance.check_metric("cosine") == "cosine"
    with pytest.raises(UsageError, match="metric must be one of"):
        distance.check_metric("manhattan")


def test_normalize_rows_gives_unit_length_and_keeps_zero_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0], [1e-20, 0.0]], dtype=np.float32)
    out = distance.normalize_rows(x)
    assert out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.array_equal(out[1], [0.0, 0.0])
    assert np.isfinite(out).all()


@pytest.mark.parametrize("metric", distance.METRICS)
def test_exact_matches_float64_reference(metric, small):
    rows = distance.prepare(metric, small[:300])
    q = distance.prepare(metric, small[300:301])[0]
    got = distance.exact(metric, q, rows)
    r64, q64 = rows.astype(np.float64), q.astype(np.float64)
    want = {
        "l2": ((r64 - q64) ** 2).sum(axis=1),
        "cosine": 1.0 - r64 @ q64,
        "ip": -(r64 @ q64),
    }[metric]
    assert np.allclose(got, want, rtol=1e-5, atol=1e-5)


def test_l2_on_sift_is_exact_integer_arithmetic(small):
    # SIFT values are whole numbers below 256, so squared distances are whole
    # numbers below 2^24 and float32 represents every one of them exactly.
    d = distance.exact("l2", small[0], small[1:200])
    want = ((small[1:200].astype(np.int64) - small[0].astype(np.int64)) ** 2).sum(axis=1)
    assert np.array_equal(d.astype(np.int64), want)


@pytest.mark.parametrize("metric", distance.METRICS)
def test_pairwise_agrees_with_exact(metric, small):
    rows = distance.prepare(metric, small[:40])
    mat = distance.pairwise(metric, rows)
    assert mat.shape == (40, 40)
    for i in (0, 7, 39):
        assert np.allclose(mat[i], distance.exact(metric, rows[i], rows), rtol=1e-4, atol=1e-2)


def test_distance_of_a_vector_to_itself(small):
    assert distance.exact("l2", small[5], small[5:6])[0] == 0.0
    unit = distance.prepare("cosine", small[5:6])
    assert abs(float(distance.exact("cosine", unit[0], unit)[0])) < 1e-6
