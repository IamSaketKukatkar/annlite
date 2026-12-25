import os

import numpy as np
import pytest

from annlite import DataError, UsageError, vecio
from tests.conftest import BASE_FILE, GT_FILE, QUERY_FILE


def test_reads_published_fvecs_and_ivecs_files():
    q = vecio.read_vectors(QUERY_FILE)
    gt = vecio.read_array(GT_FILE)
    assert q.shape == (100, 128) and q.dtype == np.float32
    assert gt.shape == (100, 100) and gt.dtype == np.int32
    assert 0 <= gt.min() and gt.max() < 10_000


def test_bvecs_fixture_holds_whole_numbers_like_the_original(sift_base):
    assert sift_base.shape == (10_000, 128)
    assert sift_base.min() >= 0 and sift_base.max() <= 255
    assert np.array_equal(sift_base, np.round(sift_base))


def test_limit_reads_a_prefix():
    assert np.array_equal(vecio.read_vectors(BASE_FILE, 7), vecio.read_vectors(BASE_FILE)[:7])
    with pytest.raises(UsageError):
        vecio.read_vectors(BASE_FILE, 0)


@pytest.mark.parametrize(
    "ext,dtype", [(".fvecs", np.float32), (".ivecs", np.int32), (".npy", np.float32)]
)
def test_write_then_read_round_trip(tmp_path, ext, dtype, small):
    path = str(tmp_path / f"v{ext}")
    arr = small[:25].astype(dtype)
    vecio.write_array(path, arr)
    assert np.array_equal(vecio.read_array(path), arr)
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]


def test_unicode_and_space_in_file_names(tmp_path, small):
    path = str(tmp_path / "vecteurs é 🌍 data.fvecs")
    vecio.write_array(path, small[:3])
    assert vecio.read_vectors(path).shape == (3, 128)


def test_missing_file_folder_and_unknown_type(tmp_path):
    with pytest.raises(DataError, match="file not found"):
        vecio.read_vectors(str(tmp_path / "nope.fvecs"))
    with pytest.raises(DataError, match="is a folder"):
        vecio.read_vectors(str(tmp_path))
    odd = tmp_path / "vectors.csv"
    odd.write_text("1,2,3\r\n", encoding="utf-8")
    with pytest.raises(DataError, match="unsupported file type"):
        vecio.read_vectors(str(odd))
    with pytest.raises(DataError, match="holds integer ids"):
        vecio.read_vectors(GT_FILE)


@pytest.mark.parametrize(
    "blob,message",
    [
        (b"", "empty or too short"),
        (b"\x01\x02", "empty or too short"),
        (np.array([0], "<i4").tobytes(), "claims dimension 0"),
        (np.array([-5], "<i4").tobytes() + b"\0" * 8, "claims dimension -5"),
        (np.array([2**30], "<i4").tobytes() + b"\0" * 8, "not a vector file"),
        (np.array([4], "<i4").tobytes() + b"\0" * 15, "not a multiple"),
    ],
)
def test_malformed_fvecs_are_rejected(tmp_path, blob, message):
    path = tmp_path / "bad.fvecs"
    path.write_bytes(blob)
    with pytest.raises(DataError, match=message):
        vecio.read_vectors(str(path))


def test_fvecs_with_inconsistent_dimension_header(tmp_path):
    rec = np.array([2], "<i4").tobytes() + np.zeros(2, "<f4").tobytes()
    bad = np.array([3], "<i4").tobytes() + np.zeros(2, "<f4").tobytes()
    path = tmp_path / "mixed.fvecs"
    path.write_bytes(rec + bad + rec)
    with pytest.raises(DataError, match="vector 1 claims dimension 3"):
        vecio.read_vectors(str(path))


def test_nan_and_infinity_are_rejected(tmp_path):
    for bad in (np.nan, np.inf):
        path = str(tmp_path / "x.npy")
        np.save(path, np.array([[1.0, bad]], dtype=np.float32))
        with pytest.raises(DataError, match="NaN or infinity"):
            vecio.read_vectors(path)


def test_npy_edge_cases(tmp_path):
    empty = str(tmp_path / "empty.npy")
    np.save(empty, np.zeros((0, 4), dtype=np.float32))
    with pytest.raises(DataError, match="contains no vectors"):
        vecio.read_vectors(empty)
    cube = str(tmp_path / "cube.npy")
    np.save(cube, np.zeros((2, 2, 2), dtype=np.float32))
    with pytest.raises(DataError, match="2-D array"):
        vecio.read_vectors(cube)
    text = str(tmp_path / "text.npy")
    np.save(text, np.array([["a", "b"]]))
    with pytest.raises(DataError, match="expected numbers"):
        vecio.read_vectors(text)
    junk = tmp_path / "junk.npy"
    junk.write_bytes(b"this is not a numpy file at all")
    with pytest.raises(DataError, match="not a readable .npy"):
        vecio.read_vectors(str(junk))


def test_npy_with_pickled_objects_is_refused(tmp_path):
    path = str(tmp_path / "obj.npy")
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(DataError):
        vecio.read_vectors(path)


def test_npy_file_is_released_after_reading(tmp_path, small):
    # Windows refuses to delete a file that is still memory-mapped.
    path = str(tmp_path / "v.npy")
    np.save(path, small[:10])
    vecio.read_vectors(path)
    os.remove(path)
    assert not os.path.exists(path)


def test_read_ids_from_text_with_crlf_commas_and_blank_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_bytes(b"3\r\n5, 8\r\n\r\n13\r\n")
    assert vecio.read_ids(str(path)).tolist() == [3, 5, 8, 13]


@pytest.mark.parametrize("bad", ["-1", "1.5", "abc", "٣", "99999999999999999999"])
def test_bad_ids_are_rejected(bad):
    with pytest.raises(DataError, match="not a valid id"):
        vecio.parse_ids([bad], "--ids")


def test_read_ids_rejects_float_arrays(tmp_path):
    path = str(tmp_path / "ids.npy")
    np.save(path, np.array([[1.5, 2.5]]))
    with pytest.raises(DataError, match="whole numbers"):
        vecio.read_ids(path)
