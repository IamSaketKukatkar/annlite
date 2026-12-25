"""Reading and writing vector files.

Supported formats, chosen by file extension:

* ``.fvecs`` / ``.bvecs`` / ``.ivecs``: the TEXMEX layout used by SIFT1M and
  GIST1M. Each vector is a little-endian int32 dimension followed by that many
  float32 / uint8 / int32 values.
* ``.npy``: a NumPy array file (2-D, numeric). Loaded with pickling disabled.

Every reader checks the file size against the layout before trusting it and
reports problems as a one-line :class:`DataError`.
"""

from __future__ import annotations

import os

import numpy as np

from annlite.errors import DataError, UsageError

_VECS = {".fvecs": np.dtype("<f4"), ".bvecs": np.dtype("<u1"), ".ivecs": np.dtype("<i4")}
MAX_DIM = 65536


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def _size(path: str) -> int:
    if os.path.isdir(path):
        raise DataError(f"{path} is a folder, not a vector file")
    try:
        return os.path.getsize(path)
    except FileNotFoundError:
        raise DataError(f"file not found: {path}") from None
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc.strerror or exc}") from None


def _read_vecs(path: str, dtype: np.dtype, limit: int | None) -> np.ndarray:
    size = _size(path)
    if size < 4:
        raise DataError(f"{path}: file is empty or too short to hold a vector")
    try:
        with open(path, "rb") as fh:
            dim = int(np.frombuffer(fh.read(4), dtype="<i4")[0])
            if not 1 <= dim <= MAX_DIM:
                raise DataError(f"{path}: first vector claims dimension {dim}; not a vector file")
            record = 4 + dim * dtype.itemsize
            if size % record:
                raise DataError(
                    f"{path}: size {size} is not a multiple of the {record}-byte record "
                    f"for dimension {dim} (truncated or wrong format)"
                )
            n = size // record
            if limit is not None:
                n = min(n, limit)
            fh.seek(0)
            raw = np.fromfile(fh, dtype=np.uint8, count=n * record).reshape(n, record)
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc.strerror or exc}") from None
    dims = raw[:, :4].copy().view("<i4").ravel()
    if (dims != dim).any():
        bad = int(np.flatnonzero(dims != dim)[0])
        raise DataError(f"{path}: vector {bad} claims dimension {int(dims[bad])}, expected {dim}")
    return raw[:, 4:].copy().view(dtype).reshape(n, dim)


def _read_npy(path: str, limit: int | None) -> np.ndarray:
    _size(path)
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except (ValueError, EOFError, OSError) as exc:
        raise DataError(f"{path}: not a readable .npy array ({exc})") from None
    try:
        if arr.ndim == 1:
            arr = arr.reshape(1, -1) if arr.dtype.kind == "f" else arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise DataError(f"{path}: expected a 2-D array, found {arr.ndim} dimensions")
        if arr.dtype.kind not in "fiu":
            raise DataError(f"{path}: expected numbers, found dtype {arr.dtype}")
        out = np.array(arr[:limit] if limit is not None else arr)
    finally:
        mm = getattr(arr, "_mmap", None)
        del arr
        if mm is not None:
            mm.close()  # Windows cannot replace or delete a file that is still mapped
    return out


def read_array(path: str, limit: int | None = None) -> np.ndarray:
    """Read a 2-D array in its stored dtype (use for ids and ground truth)."""
    if limit is not None and limit < 1:
        raise UsageError("limit must be at least 1")
    ext = _ext(path)
    _size(path)  # missing file or folder is reported before the extension is judged
    if ext in _VECS:
        return _read_vecs(path, _VECS[ext], limit)
    if ext == ".npy":
        return _read_npy(path, limit)
    raise DataError(f"{path}: unsupported file type {ext or '(none)'}; use .fvecs, .bvecs or .npy")


def read_vectors(path: str, limit: int | None = None) -> np.ndarray:
    """Read vectors as float32 and reject empty files, NaN and infinity."""
    if _ext(path) == ".ivecs":
        raise DataError(f"{path}: .ivecs holds integer ids, not vectors")
    arr = read_array(path, limit)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise DataError(f"{path}: contains no vectors")
    if arr.shape[1] > MAX_DIM:
        raise DataError(f"{path}: dimension {arr.shape[1]} is above the limit of {MAX_DIM}")
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(out).all():
        raise DataError(f"{path}: contains NaN or infinity")
    return out


def read_ids(path: str) -> np.ndarray:
    """Read a flat list of non-negative integer ids (.npy, .ivecs, or text, one per line)."""
    ext = _ext(path)
    if ext in (".npy", ".ivecs"):
        arr = read_array(path)
        if arr.dtype.kind not in "iu":
            raise DataError(f"{path}: ids must be whole numbers, found {arr.dtype}")
        return arr.astype(np.int64).ravel()
    size = _size(path)
    if size > 1 << 30:
        raise DataError(f"{path}: id list is too large")
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from None
    return parse_ids(text.replace(",", "\n").split(), path)


def parse_ids(tokens: list[str], where: str) -> np.ndarray:
    out = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if not tok.isascii() or not tok.isdigit() or len(tok) > 19 or int(tok) > 2**63 - 1:
            raise DataError(f"{where}: {tok!r} is not a valid id (whole number, 0 or more)")
        out.append(int(tok))
    return np.array(out, dtype=np.int64)


def write_array(path: str, arr: np.ndarray) -> None:
    """Write a 2-D array as .fvecs / .ivecs / .bvecs / .npy, atomically."""
    ext = _ext(path)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            if ext in _VECS:
                dtype = _VECS[ext]
                body = np.ascontiguousarray(arr, dtype=dtype)
                rec = np.empty((body.shape[0], 4 + body.shape[1] * dtype.itemsize), dtype=np.uint8)
                rec[:, :4] = np.array([body.shape[1]], dtype="<i4").view(np.uint8)
                rec[:, 4:] = body.view(np.uint8).reshape(body.shape[0], -1)
                fh.write(memoryview(rec).cast("B"))
            elif ext == ".npy":
                np.save(fh, arr, allow_pickle=False)
            else:
                raise DataError(f"{path}: unsupported output type {ext or '(none)'}")
        os.replace(tmp, path)
    except OSError as exc:
        raise DataError(f"cannot write {path}: {exc.strerror or exc}") from None
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
