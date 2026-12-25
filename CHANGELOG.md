# Changelog

## 0.1.0 (2026-12-25)

First release.

- Four index types behind one interface: exact brute force (`FlatIndex`),
  HNSW (`HNSWIndex`), IVF-Flat (`IVFFlatIndex`) and IVF-PQ (`IVFPQIndex`),
  for squared L2, cosine and inner-product distance.
- Add, delete (tombstones), filtered search (id list or function) and
  `compact()` on every index type.
- One-file index format with a CRC-32 on the header and on every section,
  atomic writes, and structural validation on load.
- HNSW graph checker: degree bounds, link validity, layer membership,
  entry point, and reachability from the entry point.
- CLI: `build`, `add`, `delete`, `compact`, `query`, `info`, `verify`, `gt`,
  `bench` (recall@k versus queries per second, bytes per vector) and
  `mutants` (11 planted bugs that the self-check battery must catch).
- Readers and writers for `.fvecs`, `.bvecs`, `.ivecs` and `.npy`.
- Dev-only scripts to convert ann-benchmarks HDF5 files and to compare
  against hnswlib and FAISS.
