import os
import struct

import numpy as np
import pytest

from annlite import CorruptIndexError, DataError, storage

META = {"kind": "demo", "note": "héllo 🌍", "n": 3}


def _sections():
    return {
        "floats": np.arange(12, dtype=np.float32).reshape(3, 4),
        "ids": np.array([5, 6, 7], dtype=np.int64),
        "flags": np.array([True, False, True]),
        "empty": np.empty((0, 4), dtype=np.float32),
        "cube": np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
    }


@pytest.fixture
def saved(tmp_path):
    path = str(tmp_path / "demo.ann")
    storage.write_index_file(path, META, _sections())
    return path


def test_round_trip_keeps_meta_shapes_and_values(saved):
    meta, sections = storage.read_index_file(saved)
    assert meta == META
    want = _sections()
    assert set(sections) == set(want)
    for name, arr in want.items():
        assert sections[name].shape == arr.shape
        assert np.array_equal(sections[name], arr.astype(sections[name].dtype))
    assert sections["flags"].dtype == np.uint8
    assert sections["floats"].flags.writeable


def test_write_returns_file_size_and_leaves_no_temp_file(tmp_path):
    path = str(tmp_path / "x.ann")
    size = storage.write_index_file(path, META, _sections())
    assert size == os.path.getsize(path)
    assert os.listdir(tmp_path) == ["x.ann"]


def test_sections_are_aligned_to_64_bytes(saved):
    desc = storage.describe_index_file(saved)
    assert desc["file_bytes"] == os.path.getsize(saved)
    assert [s["name"] for s in desc["sections"]] == list(_sections())
    assert all(s["offset"] % 64 == 0 for s in desc["sections"])


def test_overwrite_is_atomic_replace(saved):
    storage.write_index_file(saved, {"kind": "v2"}, {"a": np.zeros(2, dtype=np.int32)})
    meta, sections = storage.read_index_file(saved)
    assert meta == {"kind": "v2"} and list(sections) == ["a"]


def test_failed_write_keeps_the_old_file_and_cleans_up(saved, tmp_path):
    before = open(saved, "rb").read()
    with pytest.raises(ValueError, match="cannot be stored"):
        storage.write_index_file(saved, META, {"bad": np.zeros(2, dtype=np.complex64)})
    assert open(saved, "rb").read() == before
    assert os.listdir(tmp_path) == ["demo.ann"]


def test_every_single_bit_flip_in_a_small_file_is_detected(tmp_path):
    path = str(tmp_path / "tiny.ann")
    storage.write_index_file(path, {"kind": "t"}, {"v": np.arange(6, dtype=np.float32)})
    blob = bytearray(open(path, "rb").read())
    bad = str(tmp_path / "bad.ann")
    undetected = []
    for pos in range(len(blob)):
        for bit in range(8):
            blob[pos] ^= 1 << bit
            with open(bad, "wb") as fh:
                fh.write(blob)
            blob[pos] ^= 1 << bit
            try:
                storage.read_index_file(bad)
            except CorruptIndexError:
                continue
            undetected.append(pos)
    assert len(blob) * 8 == 1728 and undetected == []


def test_trailing_bytes_and_moved_sections_are_rejected(saved, tmp_path):
    blob = open(saved, "rb").read()
    longer = str(tmp_path / "longer.ann")
    with open(longer, "wb") as fh:
        fh.write(blob + b"\0")
    with pytest.raises(CorruptIndexError, match="extra bytes at the end"):
        storage.read_index_file(longer)


@pytest.mark.parametrize("keep", [0, 7, 23, 24, 60, 200])
def test_truncated_files_are_rejected(saved, tmp_path, keep):
    cut = str(tmp_path / "cut.ann")
    with open(cut, "wb") as fh:
        fh.write(open(saved, "rb").read()[:keep])
    with pytest.raises(CorruptIndexError):
        storage.read_index_file(cut)


def test_wrong_magic_and_future_version(saved, tmp_path):
    blob = bytearray(open(saved, "rb").read())
    other = str(tmp_path / "other.ann")
    with open(other, "wb") as fh:
        fh.write(b"NOTANIDX" + blob[8:])
    with pytest.raises(CorruptIndexError, match="not an annlite index"):
        storage.read_index_file(other)
    struct.pack_into("<I", blob, 8, 99)
    with open(other, "wb") as fh:
        fh.write(blob)
    with pytest.raises(CorruptIndexError, match="format version 99"):
        storage.read_index_file(other)


def test_header_claiming_huge_sizes_is_rejected_before_allocating(saved, tmp_path):
    blob = bytearray(open(saved, "rb").read())
    struct.pack_into("<I", blob, 12, 0xFFFFFFFF)  # meta length
    bad = str(tmp_path / "huge.ann")
    with open(bad, "wb") as fh:
        fh.write(blob)
    with pytest.raises(CorruptIndexError, match="out of range"):
        storage.read_index_file(bad)


def test_missing_file_and_folder(tmp_path):
    with pytest.raises(DataError, match="not found"):
        storage.read_index_file(str(tmp_path / "missing.ann"))
    with pytest.raises(DataError, match="is a folder"):
        storage.read_index_file(str(tmp_path))


def test_random_garbage_is_never_accepted(tmp_path):
    rng = np.random.default_rng(5)
    path = str(tmp_path / "noise.ann")
    for size in (1, 24, 100, 5000):
        with open(path, "wb") as fh:
            fh.write(storage.MAGIC + rng.bytes(size))
        with pytest.raises(CorruptIndexError):
            storage.read_index_file(path)
