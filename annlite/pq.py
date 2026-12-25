"""Product quantization (Jegou, Douze and Schmid, 2011).

A 128-dimensional float vector takes 512 bytes. Product quantization stores an
approximation of it in ``m`` bytes:

1. Cut the vector into ``m`` equal sub-vectors.
2. For each of the ``m`` positions, learn a codebook of 256 typical
   sub-vectors with k-means.
3. Store, per position, the one-byte number of the closest codebook entry.

To compare a query with millions of codes without decoding them, first build
a small table: the distance from each query sub-vector to each of the 256
codebook entries (``m`` by 256 numbers). The distance to any stored vector is
then ``m`` table look-ups added together. The paper calls this asymmetric
distance computation (ADC): the query stays exact, only the database side is
approximate.
"""

from __future__ import annotations

import numpy as np

from annlite import bugs
from annlite.errors import UsageError
from annlite.kmeans import kmeans

_ENCODE_BLOCK = 65536


class ProductQuantizer:
    def __init__(self, dim: int, m: int, bits: int = 8) -> None:
        for name, value in (("pq_m", m), ("pq_bits", bits)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise UsageError(f"{name} must be a whole number")
        if m < 1 or dim % m != 0:
            raise UsageError(
                f"pq_m must divide the dimension evenly: {dim} dimensions cannot be cut "
                f"into {m} equal parts"
            )
        if not 1 <= bits <= 8:
            raise UsageError("pq_bits must be between 1 and 8 (codes are stored as one byte)")
        self.dim, self.m, self.bits = int(dim), int(m), int(bits)
        self.ksub = 1 << self.bits
        self.dsub = self.dim // self.m
        self.codebooks: np.ndarray | None = None  # (m, ksub, dsub)
        self._cb_sq: np.ndarray | None = None
        self._rows = np.arange(self.m)

    @property
    def trained(self) -> bool:
        return self.codebooks is not None

    def set_codebooks(self, codebooks: np.ndarray) -> None:
        self.codebooks = np.ascontiguousarray(codebooks, dtype=np.float32)
        self._cb_sq = np.einsum("jkd,jkd->jk", self.codebooks, self.codebooks)

    def train(self, x: np.ndarray, iters: int = 20, seed: int = 0) -> None:
        if x.shape[0] < self.ksub:
            raise UsageError(
                f"product quantizer needs at least {self.ksub} training vectors, got {x.shape[0]}"
            )
        books = np.empty((self.m, self.ksub, self.dsub), dtype=np.float32)
        for j in range(self.m):
            sub = x[:, j * self.dsub : (j + 1) * self.dsub]
            books[j] = kmeans(sub, self.ksub, iters=iters, seed=seed + j)
        self.set_codebooks(books)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Codes ``(n, m)`` uint8: for each sub-vector the nearest codebook entry."""
        codes = np.empty((x.shape[0], self.m), dtype=np.uint8)
        farthest = bugs.on("pq_encode_farthest")
        for start in range(0, x.shape[0], _ENCODE_BLOCK):
            block = x[start : start + _ENCODE_BLOCK]
            for j in range(self.m):
                sub = block[:, j * self.dsub : (j + 1) * self.dsub]
                scores = self._cb_sq[j][None, :] - 2.0 * (sub @ self.codebooks[j].T)
                pick = scores.argmax(axis=1) if farthest else scores.argmin(axis=1)
                codes[start : start + _ENCODE_BLOCK, j] = pick
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Rebuild approximate vectors ``(n, dim)`` from codes."""
        parts = self.codebooks[self._rows[None, :], codes]  # (n, m, dsub)
        return parts.reshape(codes.shape[0], self.dim)

    def table_l2(self, q: np.ndarray) -> np.ndarray:
        """``table[j, c]`` = squared distance from query part ``j`` to codebook entry ``c``."""
        qs = q.reshape(self.m, self.dsub)
        dots = np.einsum("jd,jkd->jk", qs, self.codebooks)
        return np.einsum("jd,jd->j", qs, qs)[:, None] - 2.0 * dots + self._cb_sq

    def table_ip(self, q: np.ndarray) -> np.ndarray:
        """``table[j, c]`` = minus the inner product of query part ``j`` and entry ``c``."""
        return -np.einsum("jd,jkd->jk", q.reshape(self.m, self.dsub), self.codebooks)

    def adc(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Asymmetric distances: sum the table entries each code points at."""
        rows = (self._rows + 1) % self.m if bugs.on("pq_table_shifted") else self._rows
        # Turn (sub-vector j, code c) into one position j * ksub + c in the
        # flattened table: a single 1-D gather, the fastest form NumPy offers.
        return table.ravel()[codes + rows * self.ksub].sum(axis=1)
