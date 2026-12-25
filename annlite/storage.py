"""The on-disk index format: one file, named sections, a CRC-32 on everything.

Layout (all integers little-endian)::

    offset 0   magic            8 bytes   b"ANNLITE\\x01"
           8   format version   u32
          12   meta length      u32       bytes of UTF-8 JSON
          16   section count    u32
          20   header CRC-32    u32       over bytes 0..20 + meta + section table
          24   meta JSON
           .   section table    one 96-byte entry per section:
                                name (32 bytes, NUL padded), dtype (8 bytes),
                                ndim u32, shape 4 x u64, offset u64, nbytes u64,
                                CRC-32 u32
           .   section data     raw array bytes, each section starting on a
                                64-byte boundary (padding is zeros)

Design notes:

* Arrays are stored as raw little-endian bytes and read back with
  ``readinto`` into a freshly allocated array. Nothing is unpickled, so a
  hostile file cannot run code.
* Every length and offset is checked against the real file size before any
  allocation, so a corrupt header cannot ask for a petabyte of memory.
* Writes go to a temporary file in the same folder, are flushed with
  ``fsync`` and then moved into place with ``os.replace``. A crash while
  saving leaves the old index or the new one, never half of each.
* Section offsets must be exactly where this writer would put them, the
  padding between sections must be zero and the file must end where the last
  section ends. Together with the checksums this means any single flipped
  bit anywhere in the file is detected.
* CRC-32 catches accidental damage (bit rot, truncated copies). It is not a
  signature: someone who edits the file on purpose can fix the checksum too.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from typing import Any

import numpy as np

from annlite import bugs
from annlite.errors import CorruptIndexError, DataError

MAGIC = b"ANNLITE\x01"
FORMAT_VERSION = 1
_FIXED = struct.Struct("<8sIII")  # magic, version, meta length, section count
_CRC = struct.Struct("<I")
_ENTRY = struct.Struct("<32s8sI4QQQI")
_ALIGN = 64
_MAX_META = 1 << 20
_MAX_SECTIONS = 64
_CHUNK = 1 << 24

# The only array types an index file may contain.
_DTYPES = {
    "float32": np.dtype("<f4"),
    "int64": np.dtype("<i8"),
    "int32": np.dtype("<i4"),
    "int16": np.dtype("<i2"),
    "int8": np.dtype("<i1"),
    "uint8": np.dtype("<u1"),
}


def _crc_of_array(arr: np.ndarray) -> int:
    view = memoryview(arr).cast("B") if arr.size else memoryview(b"")
    crc = 0
    for start in range(0, len(view), _CHUNK):
        crc = zlib.crc32(view[start : start + _CHUNK], crc)
    return crc & 0xFFFFFFFF


def _pad(n: int) -> int:
    return (-n) % _ALIGN


def write_index_file(path: str, meta: dict[str, Any], sections: dict[str, np.ndarray]) -> int:
    """Write ``meta`` and ``sections`` to ``path`` atomically. Returns the file size."""
    if len(sections) > _MAX_SECTIONS:
        raise ValueError("too many sections")
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(meta_bytes) > _MAX_META:
        raise ValueError("index metadata is too large")

    prepared: list[tuple[str, np.ndarray]] = []
    for name, arr in sections.items():
        key = arr.dtype.name
        if key == "bool":
            arr, key = arr.astype(np.uint8), "uint8"
        if key not in _DTYPES:
            raise ValueError(f"section {name!r}: dtype {arr.dtype} cannot be stored")
        if arr.ndim > 4 or len(name.encode("ascii")) > 32:
            raise ValueError(f"section {name!r} cannot be stored")
        prepared.append((name, np.ascontiguousarray(arr, dtype=_DTYPES[key])))

    table_size = _ENTRY.size * len(prepared)
    offset = _FIXED.size + _CRC.size + len(meta_bytes) + table_size
    table = b""
    layout: list[tuple[int, np.ndarray]] = []
    for name, arr in prepared:
        offset += _pad(offset)
        shape = list(arr.shape) + [0] * (4 - arr.ndim)
        table += _ENTRY.pack(
            name.encode("ascii"),
            arr.dtype.name.encode("ascii"),
            arr.ndim,
            *shape,
            offset,
            arr.nbytes,
            _crc_of_array(arr),
        )
        layout.append((offset, arr))
        offset += arr.nbytes

    fixed = _FIXED.pack(MAGIC, FORMAT_VERSION, len(meta_bytes), len(prepared))
    header_crc = zlib.crc32(table, zlib.crc32(meta_bytes, zlib.crc32(fixed))) & 0xFFFFFFFF

    folder = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(folder, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(fixed)
            fh.write(_CRC.pack(header_crc))
            fh.write(meta_bytes)
            fh.write(table)
            pos = _FIXED.size + _CRC.size + len(meta_bytes) + table_size
            for start, arr in layout:
                fh.write(b"\0" * (start - pos))
                if arr.size:
                    fh.write(memoryview(arr).cast("B"))
                pos = start + arr.nbytes
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return pos


def _open(path: str):
    if os.path.isdir(path):
        raise DataError(f"{path} is a folder, not an index file")
    try:
        return open(path, "rb")
    except FileNotFoundError:
        raise DataError(f"index file not found: {path}") from None
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc.strerror or exc}") from None


def _read_header(fh, path: str) -> tuple[dict[str, Any], list[tuple], int]:
    size = os.fstat(fh.fileno()).st_size
    head = fh.read(_FIXED.size + _CRC.size)
    if len(head) < _FIXED.size + _CRC.size:
        raise CorruptIndexError(f"{path}: too short to be an annlite index ({size} bytes)")
    magic, version, meta_len, n_sections = _FIXED.unpack_from(head)
    if magic != MAGIC:
        raise CorruptIndexError(f"{path}: not an annlite index (bad magic bytes)")
    if version != FORMAT_VERSION:
        raise CorruptIndexError(
            f"{path}: format version {version} is not supported (this build reads "
            f"version {FORMAT_VERSION})"
        )
    (stored_crc,) = _CRC.unpack_from(head, _FIXED.size)
    table_size = _ENTRY.size * n_sections
    if meta_len > _MAX_META or n_sections > _MAX_SECTIONS:
        raise CorruptIndexError(f"{path}: header sizes are out of range")
    data_start = _FIXED.size + _CRC.size + meta_len + table_size
    if data_start > size:
        raise CorruptIndexError(f"{path}: file is truncated inside the header")
    meta_bytes = fh.read(meta_len)
    table = fh.read(table_size)
    crc = zlib.crc32(table, zlib.crc32(meta_bytes, zlib.crc32(head[: _FIXED.size])))
    if crc & 0xFFFFFFFF != stored_crc:
        raise CorruptIndexError(f"{path}: header checksum mismatch")
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise CorruptIndexError(f"{path}: metadata is not valid JSON") from None
    if not isinstance(meta, dict):
        raise CorruptIndexError(f"{path}: metadata is not a JSON object")

    entries = []
    seen: set[str] = set()
    expected = data_start  # where the writer would have put the next section
    for i in range(n_sections):
        raw = _ENTRY.unpack_from(table, i * _ENTRY.size)
        name = raw[0].rstrip(b"\0").decode("ascii", "replace")
        dtype_name = raw[1].rstrip(b"\0").decode("ascii", "replace")
        ndim, shape, offset, nbytes, crc32 = raw[2], raw[3:7], raw[7], raw[8], raw[9]
        if dtype_name not in _DTYPES or ndim > 4 or name in seen or not name:
            raise CorruptIndexError(f"{path}: section table entry {i} is invalid")
        seen.add(name)
        dtype = _DTYPES[dtype_name]
        shape = tuple(int(s) for s in shape[:ndim])
        count = 1
        for s in shape:
            count *= s
        if count * dtype.itemsize != nbytes or offset + nbytes > size:
            raise CorruptIndexError(
                f"{path}: section {name!r} does not fit in the file (truncated or corrupt)"
            )
        if offset != expected + _pad(expected):
            raise CorruptIndexError(f"{path}: section {name!r} is not where the layout puts it")
        expected = offset + nbytes
        entries.append((name, dtype, shape, int(offset), int(nbytes), int(crc32)))
    if expected != size:
        raise CorruptIndexError(
            f"{path}: file is {size} bytes but the header describes {expected} "
            "(truncated, or extra bytes at the end)"
        )
    return meta, entries, size


def read_index_file(path: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read and checksum an index file. Raises ``CorruptIndexError`` on any damage."""
    with _open(path) as fh:
        meta, entries, _ = _read_header(fh, path)
        sections: dict[str, np.ndarray] = {}
        for name, dtype, shape, offset, nbytes, crc32 in entries:
            # The few alignment bytes before a section are not under any
            # checksum, so they are required to be zero: with that, no byte
            # of the file can change without being noticed.
            if any(fh.read(offset - fh.tell())):
                raise CorruptIndexError(f"{path}: non-zero padding before section {name!r}")
            arr = np.empty(shape, dtype=dtype)
            if nbytes:
                got = fh.readinto(memoryview(arr).cast("B"))
                if got != nbytes:
                    raise CorruptIndexError(f"{path}: section {name!r} is truncated")
            if _crc_of_array(arr) != crc32 and not bugs.on("storage_skip_crc"):
                raise CorruptIndexError(
                    f"{path}: checksum mismatch in section {name!r} (starts at byte {offset})"
                )
            sections[name] = arr.astype(dtype.newbyteorder("="), copy=False)
    return meta, sections


def describe_index_file(path: str) -> dict[str, Any]:
    """Header and section table only (no array data is read)."""
    with _open(path) as fh:
        meta, entries, size = _read_header(fh, path)
    return {
        "file_bytes": size,
        "meta": meta,
        "sections": [
            {"name": n, "dtype": d.name, "shape": list(s), "offset": o, "bytes": b, "crc32": c}
            for n, d, s, o, b, c in entries
        ],
    }
