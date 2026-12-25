# annlite

![CI](https://github.com/IamSaketKukatkar/annlite/actions/workflows/ci.yml/badge.svg)

Approximate nearest-neighbour vector search written from the papers: HNSW,
IVF-Flat and IVF-PQ, with exact search as the ground truth, a checksummed
index file, deletes, filtered search and a benchmark that reports recall
against speed and memory. NumPy is the only dependency.

**Headline result (25 December 2026, SIFT1M: 1,000,000 vectors, 128
dimensions, all 10,000 queries, ground truth published with the data set).**
At the same parameters (M = 16, ef_construction = 200), this HNSW finds the
same neighbours as the two reference C++ libraries:

| ef | annlite recall@10 | hnswlib recall@10 | FAISS recall@10 | annlite CPU ms/query | hnswlib | FAISS |
|---|---|---|---|---|---|---|
| 10 | 0.7081 | 0.7078 | 0.7164 | 0.161 | 0.050 | 0.029 |
| 40 | 0.9287 | 0.9287 | 0.9344 | 0.453 | 0.097 | 0.054 |
| 160 | 0.9938 | 0.9940 | 0.9943 | 1.450 | 0.304 | 0.198 |
| 320 | 0.9989 | 0.9990 | 0.9989 | 2.514 | 0.542 | 0.399 |

Recall is within 0.03 points of hnswlib at every setting. Speed is not: one
query costs 3 to 5 times the CPU of hnswlib and 6 to 8 times that of FAISS,
and building the graph took 61 minutes on one core against about a minute
and a half for the C++ libraries on ten. The full tables, the machine and
its load are below.

## Why this exists

Every retrieval-augmented system starts with the same step: turn text into
vectors, then find the stored vectors closest to the question's vector.
With a million vectors, comparing against all of them takes 13 ms per query
on this laptop; the indexes here answer in under 1 ms by looking at a small,
well-chosen part of the data, at the cost of sometimes missing a true
neighbour.

Most people use FAISS or hnswlib for this and treat the knobs (`M`, `ef`,
`nprobe`, PQ code size) as magic numbers. I wanted to know what each knob
does, what it costs in memory, and what breaks when the algorithm is subtly
wrong. So this is the three standard index types built from the original
papers, with the measurements needed to trust them.

It is a learning and portfolio project, not a replacement for FAISS. The
"Limitations" section says exactly where it falls short.

## Quick start

Python 3.11 or newer.

```sh
git clone https://github.com/IamSaketKukatkar/annlite.git
cd annlite
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip
```

A 10,000-vector slice of a public data set ships with the tests, so this
works straight away:

```sh
annlite build tests/data/siftsmall_base.bvecs -o sift.ann --type hnsw
annlite query sift.ann tests/data/siftsmall_query.fvecs -k 5 --limit 3
annlite bench tests/data/siftsmall_base.bvecs tests/data/siftsmall_query.fvecs \
        --gt tests/data/siftsmall_groundtruth.ivecs
```

Commands: `build`, `add`, `delete`, `compact`, `query`, `info`, `verify`,
`gt` (exact ground truth), `bench`, `mutants`. Each has `--help`; `query`,
`info`, `verify` and `bench` can print JSON; `-o -` writes to standard
output. Vectors are read from `.fvecs`, `.bvecs` or `.npy` files.

As a library:

```python
import numpy as np
from annlite import HNSWIndex, load_index

vectors = np.random.default_rng(0).random((5000, 64), dtype=np.float32)
index = HNSWIndex(dim=64, metric="cosine", M=16, ef_construction=200)
index.add(vectors)  # ids 0, 1, 2, ...
ids, dist = index.search(vectors[:3], k=5, ef=64)  # arrays of shape (3, 5)
index.delete([7, 8])
ids, dist = index.search(vectors[7], k=5, allow=range(0, 100))  # filtered
index.save("demo.ann")
index = load_index("demo.ann")  # checks every checksum
```

`examples/library_tour.py` shows all four index types.

## A real run

25 December 2026, on the 10,000-vector `siftsmall` set that ships in
`tests/data` (copied to the working folder as `base.bvecs` and
`query.fvecs`). Output pasted unedited.

```text
$ annlite build base.bvecs -o sift.ann --type hnsw --M 16 --ef-construction 200
read 10,000 vectors of dimension 128 from base.bvecs
  hnsw add: 10,000/10,000 (10 s)
built hnsw index: 10,000 vectors, dimension 128, metric l2, 10.1 s
wrote sift.ann (6,512,620 bytes, 651.3 per vector)

$ annlite info sift.ann
sift.ann: hnsw index, format version 1
vectors: 10,000 live, 0 tombstoned, dimension 128
metric: l2
parameters: M=16, ef_construction=200, entry=2172, heuristic=True, max_level=3, seed=0
build time recorded: 10.1 s
file size: 6,512,620 bytes (651.3 per vector)
sections (name, type, shape, bytes, crc32):
  vectors        float32  10000x128             5,120,000  1bf013ba
  levels         int8     10000                    10,000  48702789
  links0         int32    10000x32              1,280,000  a22459d4
  cnt0           int16    10000                    20,000  01f74071
  up_off         int32    10000                    40,000  2d8184c9
  up_links       int32    630x16                   40,320  369b8d5a
  up_cnt         int16    630                       1,260  80763c63

$ annlite query sift.ann query.fvecs -k 5 --limit 1 --ef 100
query 0: 2176:76608 3752:77004 882:79702 4009:80450 2837:80995
1 queries in 0.8 ms (1,259 per second)
```

Each result is `id:distance`. The published ground-truth file lists
2176, 3752, 882, 4009, 2837 as the first five neighbours of query 0, in that
order. Now delete the two best, then search with a filter:

```text
$ annlite delete sift.ann --ids 2176,3752
deleted 2 vectors; index now holds 9,998 live and 2 tombstoned

$ annlite query sift.ann query.fvecs -k 5 --limit 1 --ef 100
query 0: 882:79702 4009:80450 2837:80995 190:85812 3615:95662
1 queries in 0.8 ms (1,250 per second)

$ annlite query sift.ann query.fvecs -k 5 --limit 1 --allow-range 0:1000
query 0: 882:79702 190:85812 816:96741 224:98494 292:98910
1 queries in 2.0 ms (500 per second)

$ annlite compact sift.ann -o compacted.ann
compacted: 10,000 slots (2 tombstoned) -> 9,998 slots; wrote compacted.ann (6,591,404 bytes)
```

(The compacted file is larger because ids are no longer 0..N-1, so an id
table of 8 bytes per vector is now stored.) Flip one bit in a copy of the
file and it is refused:

```text
$ annlite verify damaged.ann
PROBLEM: damaged.ann: checksum mismatch in section 'vectors' (starts at byte 11072)
FAILED
[exit 1]

$ annlite query damaged.ann query.fvecs -k 5 --limit 1
annlite: corrupt index: damaged.ann: checksum mismatch in section 'vectors' (starts at byte 11072)
[exit 1]
```

`annlite bench` on the same data, also unedited (first rows of each index):

```text
annlite bench: 10,000 base vectors, 128 dimensions, 100 queries, metric l2, k=10
machine: macOS-26.6-arm64-arm-64bit, 10 CPUs, Python 3.12.16, NumPy 2.5.5; one query at a time on one Python thread
system load average when the report was written (1, 5, 15 min): 1.79, 3.22, 7.51

index  build                       search               recall@10  QPS     p50 ms  p99 ms  CPU ms
flat   -                           -                    1.0000     12,888  0.08    0.11    0.08
hnsw   M=16 efC=200                ef=10                0.9390     11,138  0.09    0.12    0.09
hnsw   M=16 efC=200                ef=20                0.9840     7,287   0.14    0.16    0.14
hnsw   M=16 efC=200                ef=40                0.9980     4,296   0.23    0.26    0.23
hnsw   M=16 efC=200                ef=80                1.0000     2,350   0.43    0.46    0.43
ivf    nlist=100                   nprobe=4             0.8530     25,664  0.04    0.04    0.04
ivf    nlist=100                   nprobe=16            0.9950     13,459  0.07    0.09    0.07
ivf    nlist=100                   nprobe=32            1.0000     8,650   0.12    0.13    0.12
ivfpq  nlist=100 pq_m=16           nprobe=16            0.7560     3,277   0.30    0.34    0.30
ivfpq  nlist=100 pq_m=16 raw=True  nprobe=16 rerank=10  0.9950     3,123   0.32    0.35    0.32
```

Two honest readings of that small table. The `flat` row has recall 1.0000:
my exact search agrees with the ground truth the data set's authors
published, on every query. And at 10,000 vectors exact search is *faster*
than HNSW: an index only pays off when the data is large, which is why the
real measurements below use a million vectors.

## Results on one million vectors

**Data.** Two standard public benchmark sets, downloaded for this project
and not included in the repository:

| name | vectors | dimensions | queries | distance | source |
|---|---|---|---|---|---|
| SIFT1M (`ANN_SIFT1M`, the full set, not the 10K `siftsmall`) | 1,000,000 | 128 | 10,000 | squared Euclidean | TEXMEX corpus, `sift.tar.gz` |
| GloVe-100 (`glove-100-angular`) | 1,183,514 | 100 | 10,000 | cosine | ann-benchmarks HDF5 file |

Both come with exact ground truth computed by their publishers, which is
what recall is measured against. The 10K `siftsmall` set from the same
corpus is used only for the tests and the demo above.

**Machine.** Apple M5 laptop (10 cores: 4 performance, 6 efficiency),
16 GB RAM, macOS 26.6, CPython 3.12.16, NumPy 2.5.5 (Accelerate BLAS held to
one thread). On mains power, low power mode off. Run on 25 December 2026.

**Load, stated plainly.** This is a laptop that was running other heavy
jobs the same day. For most of the two one-million-vector HNSW builds the
1-minute load average was between 25 and 80 on 10 cores (it fell below 10
only in the last quarter of an hour), so those build times (61 and 70
minutes) are inflated, by how much I cannot say exactly.
The query measurements were taken later, with the load average between 1.4
and 14; each result file in `docs/results/` records the load average at the
moment it was written. Because wall-clock speed is unreliable on a busy
machine, the tables also give **CPU time per query** (`process_time`), which
does not count time spent waiting for a core. Read every QPS figure as
"about", and none of them as a clean-room benchmark.

**Method.** One query at a time, one Python thread, one BLAS thread, k = 10.
Recall@10 is the share of the true 10 nearest neighbours that were returned,
counting a result as correct if it is no farther than the true 10th
neighbour (so ties are not punished).

### SIFT1M: recall against speed

Every index type, first 2,000 queries (`docs/results/sift1m_bench.json`,
load average 3.5 when written):

| index | build parameters | search | recall@10 | QPS (wall) | CPU ms/query |
|---|---|---|---|---|---|
| flat (exact) | - | - | 1.0000 | 74 | 13.52 |
| hnsw | M=16 efC=200 | ef=10 | 0.6804 | 5,170 | 0.19 |
| hnsw | M=16 efC=200 | ef=20 | 0.8181 | 3,486 | 0.29 |
| hnsw | M=16 efC=200 | ef=40 | 0.9167 | 2,180 | 0.46 |
| hnsw | M=16 efC=200 | ef=80 | 0.9702 | 1,358 | 0.74 |
| hnsw | M=16 efC=200 | ef=160 | 0.9923 | 723 | 1.38 |
| hnsw | M=16 efC=200 | ef=320 | 0.9987 | 399 | 2.51 |
| ivf | nlist=1000 | nprobe=1 | 0.3569 | 17,382 | 0.06 |
| ivf | nlist=1000 | nprobe=4 | 0.6816 | 7,585 | 0.13 |
| ivf | nlist=1000 | nprobe=8 | 0.8235 | 5,121 | 0.20 |
| ivf | nlist=1000 | nprobe=16 | 0.9240 | 3,050 | 0.33 |
| ivf | nlist=1000 | nprobe=32 | 0.9749 | 1,510 | 0.66 |
| ivf | nlist=1000 | nprobe=64 | 0.9960 | 830 | 1.21 |
| ivfpq, codes only | nlist=1000 pq_m=16 | nprobe=1 | 0.2949 | 13,246 | 0.08 |
| ivfpq, codes only | nlist=1000 pq_m=16 | nprobe=8 | 0.5164 | 2,078 | 0.48 |
| ivfpq, codes only | nlist=1000 pq_m=16 | nprobe=64 | 0.5546 | 279 | 3.58 |
| ivfpq + raw vectors | nlist=1000 pq_m=16 | nprobe=8 rerank=10 | 0.8171 | 2,027 | 0.49 |
| ivfpq + raw vectors | nlist=1000 pq_m=16 | nprobe=32 rerank=10 | 0.9548 | 499 | 1.87 |
| ivfpq + raw vectors | nlist=1000 pq_m=16 | nprobe=64 rerank=10 | 0.9725 | 294 | 3.40 |

(The JSON file has every `nprobe` step and the p50/p99 latencies. HNSW over
all 10,000 queries is in the comparison table below; the two agree within
three points at low `ef`, where 2,000 queries is a small sample.)

What the table says:

* Exact search is 13.5 ms of CPU per query. HNSW at `ef=160` gets 99.2 % of
  the true neighbours in 1.4 ms, about 10 times cheaper; at `ef=40` it gets
  91.7 % for 0.46 ms, about 30 times cheaper.
* At around 97 % recall IVF-Flat (`nprobe=32`, 0.66 ms) is slightly *cheaper*
  than HNSW (`ef=80`, 0.74 ms) in this implementation, because scanning a
  cell is one vectorised NumPy call while the HNSW walk is a Python loop. In
  the C++ libraries the order is reversed (see the comparison below): FAISS
  HNSW needs 0.10 ms at that recall and FAISS IVF 0.56 ms. That is a fact
  about Python, not about the algorithms.
* IVF-PQ with codes only stops at about 55 % recall however many cells are
  probed: 16 bytes cannot rank the top 10 precisely. Re-scoring the best 100
  candidates with the raw vectors lifts that to 97 %.
* IVF-PQ is slower than IVF-Flat here at every setting. Its table look-ups
  are a NumPy gather, which is slower than the BLAS product IVF-Flat uses.
  In annlite PQ buys memory, not speed.

### SIFT1M: memory

| index | file size | bytes per vector | Python heap after load, per vector | where the bytes go (per vector) |
|---|---|---|---|---|
| flat | 512.0 MB | 512.0 | 526.0 | vectors 512.0 (128 float32) |
| hnsw, M=16 | 651.4 MB | 651.4 | 664.4 | vectors 512.0, layer-0 links 128.0, upper-layer links and offsets 8.4, link counts 2.0, levels 1.0 |
| ivf, nlist=1000 | 520.5 MB | 520.5 | 533.9 | vectors 512.0, cell number 4.0, slot number 4.0, centroids 0.5 |
| ivfpq, codes only, pq_m=16 | 24.7 MB | 24.7 | 33.9 | codes 16.0, cell number 4.0, slot number 4.0, centroids 0.5, codebooks 0.1 |
| ivfpq + raw vectors | 536.7 MB | 536.7 | 545.9 | raw vectors 512.0, then as above |

Notes that keep this table honest:

* "File size" is the real size of the saved index. "Heap after load" is
  what `tracemalloc` reports after `load_index`; it is higher because some
  helper arrays are rebuilt in memory (squared norms, the visited-stamp
  array for HNSW, the deleted flags).
* The HNSW graph costs 139 bytes per vector on top of the vectors, of which
  128 are the layer-0 link table: 32 slots of 4 bytes, allocated whether
  used or not. The average node uses 21 of its 32 slots, so a variable-width
  layout would save about 44 bytes per vector at the cost of a more complex
  file. I chose the fixed layout (see design decisions).
* IVF-PQ at 24.7 bytes per vector is 21 times smaller than exact storage,
  but only 16 of those bytes are the PQ code. The other 8 are bookkeeping
  that lets `delete` and id lookup work; FAISS stores an 8-byte id per
  vector for the same reason.
* If you pass your own ids, add 8 bytes per vector to every row, plus a
  Python dictionary (not counted here) if you delete or look up by id.

### SIFT1M: against hnswlib and FAISS

These libraries are **not** used by annlite; they are installed only by the
optional `compare` extra so that `scripts/compare_reference.py` can run them
on the same data with the same parameters (hnswlib 0.8.0 and faiss-cpu 1.16.1 from PyPI, both restricted to one
thread while querying).

HNSW, M=16, ef_construction=200, all 10,000 queries
(`docs/results/sift1m_compare_hnsw.json`, load average 14 when written):

| ef | annlite recall@10 | hnswlib | FAISS | annlite QPS | hnswlib | FAISS | annlite CPU ms | hnswlib | FAISS |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.7081 | 0.7078 | 0.7164 | 6,197 | 19,918 | 34,575 | 0.161 | 0.050 | 0.029 |
| 20 | 0.8404 | 0.8403 | 0.8469 | 3,659 | 16,480 | 29,801 | 0.273 | 0.061 | 0.034 |
| 40 | 0.9287 | 0.9287 | 0.9344 | 2,206 | 10,316 | 18,364 | 0.453 | 0.097 | 0.054 |
| 80 | 0.9755 | 0.9756 | 0.9782 | 1,230 | 5,876 | 9,965 | 0.813 | 0.170 | 0.100 |
| 160 | 0.9938 | 0.9940 | 0.9943 | 689 | 3,290 | 5,057 | 1.450 | 0.304 | 0.198 |
| 320 | 0.9989 | 0.9990 | 0.9989 | 398 | 1,844 | 2,507 | 2.514 | 0.542 | 0.399 |

IVF-Flat and IVF-PQ against FAISS, nlist=1000, pq_m=16, first 2,000 queries
(`docs/results/sift1m_compare_ivf.json`, load average 10):

| nprobe | annlite IVF recall@10 | FAISS IVF | annlite CPU ms | FAISS | annlite IVF-PQ recall@10 | FAISS IVF-PQ | annlite CPU ms | FAISS |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3569 | 0.3548 | 0.052 | 0.030 | 0.2949 | 0.2948 | 0.077 | 0.048 |
| 4 | 0.6816 | 0.6815 | 0.114 | 0.059 | 0.4682 | 0.4713 | 0.253 | 0.053 |
| 16 | 0.9240 | 0.9183 | 0.327 | 0.227 | 0.5426 | 0.5449 | 0.903 | 0.105 |
| 64 | 0.9960 | 0.9955 | 1.089 | 1.882 | 0.5546 | 0.5591 | 3.364 | 0.317 |

Build time for the one-million-vector HNSW: annlite 3,682 s on one thread
(on the loaded machine), hnswlib 86 s and FAISS 57 s on ten threads. For a
like-for-like figure I rebuilt on the first 100,000 SIFT vectors with every
library on **one** thread and the machine nearly idle (load average 1.4 to
1.8, `docs/results/sift100k_compare_hnsw_1thread.json`): annlite 125 s,
hnswlib 15.3 s, FAISS 9.6 s, with recall@10 at ef=80 of 0.9933, 0.9933 and
0.9935. So annlite builds about 8 times slower than hnswlib and 13 times
slower than FAISS per core.

Reading this honestly:

* **Recall matches.** HNSW is within 0.03 points of hnswlib everywhere and
  within 0.9 points of FAISS (FAISS is a little ahead at low `ef`; its
  graph construction differs in details). IVF-Flat and IVF-PQ are within
  0.6 points of FAISS. The three implementations use different random
  numbers and different k-means, so identical numbers are not expected;
  numbers this close are what "the same algorithm" looks like.
* **Speed does not match, and should not be expected to.** annlite HNSW
  costs 3.2 to 4.8 times the CPU of hnswlib per query and 5.6 to 8.4 times
  that of FAISS. IVF-PQ is up to 11 times slower than FAISS.
* The one row where annlite looks faster than FAISS (IVF-Flat, nprobe=64) is
  not a win worth claiming. I do not know why FAISS slowed down on that
  one row (the machine was loaded at the time, and the GloVe run shows no
  such effect); I report it because it was measured.

### GloVe-100 (cosine): a harder data set

SIFT is an easy case. GloVe-100 word vectors are much harder for every
method; the same settings give far lower recall. First 2,000 queries for
the annlite-only columns, all 10,000 for HNSW against the references
(`docs/results/glove100_*.json`, load average 1.7 to 10):

| HNSW M=16 efC=200 | annlite recall@10 | hnswlib | FAISS | annlite CPU ms | hnswlib | FAISS |
|---|---|---|---|---|---|---|
| ef=10 | 0.4750 | 0.4698 | 0.4761 | 0.130 | 0.053 | 0.038 |
| ef=40 | 0.7033 | 0.7032 | 0.7067 | 0.338 | 0.096 | 0.057 |
| ef=160 | 0.8499 | 0.8502 | 0.8499 | 1.059 | 0.300 | 0.198 |
| ef=320 | 0.8985 | 0.8988 | 0.8964 | 1.995 | 0.481 | 0.394 |

| nlist=1088, pq_m=10 | annlite IVF recall@10 | FAISS IVF | annlite IVF-PQ (codes only) | FAISS IVF-PQ | annlite IVF-PQ + rerank 10 |
|---|---|---|---|---|---|
| nprobe=1 | 0.3803 | 0.3768 | 0.1994 | 0.1699 | 0.3512 |
| nprobe=8 | 0.7069 | 0.7205 | 0.2801 | 0.2284 | 0.5796 |
| nprobe=64 | 0.9033 | 0.9242 | 0.2987 | 0.2397 | 0.6508 |

| GloVe-100 memory | file size | bytes per vector |
|---|---|---|
| flat | 473.4 MB | 400.0 |
| hnsw, M=16 | 638.4 MB | 539.4 |
| ivf, nlist=1088 | 483.3 MB | 408.4 |
| ivfpq, codes only, pq_m=10 | 21.9 MB | 18.5 |

* HNSW again tracks both libraries within 0.6 points. With M=16 nobody gets
  past 90 % at ef=320 on this data; a larger `M` is the usual answer and I
  did not have the hours to build it in Python.
* annlite's IVF-Flat is up to 2.6 points **below** FAISS at high `nprobe`.
  The likely cause is my k-means (random starting points, 20 rounds, a
  100,000-vector training sample); I have not proved that.
* annlite's IVF-PQ is 3 to 6 points **above** FAISS's here. I do not claim
  it is better: the codebooks are trained differently and 10 bytes per
  vector is in the regime where small training differences move recall a
  lot. Either way, 10-byte codes alone are not usable on this data (30 %
  recall), and exact re-ranking of 100 candidates only reaches 65 %.
* 20 of the 1,183,514 nodes in the GloVe HNSW graph cannot be reached from
  the entry point (no other node links to them), so they can never be
  returned. On SIFT1M the count is 0. `annlite verify` reports this number.

### Filtered search: when to stop walking the graph

SIFT1M HNSW index, 200 queries, ef=100, with a random share of the ids
allowed. Each row forces one strategy (`docs/results/sift1m_filter.json`,
load average 2.2). Recall is against exact search over the allowed vectors.

| share of ids allowed | graph walk: recall@10 | ms/query | exact scan of allowed: recall@10 | ms/query |
|---|---|---|---|---|
| 50 % | 0.9920 | 1.39 | 1.0000 | 36.35 |
| 20 % | 0.9990 | 3.21 | 1.0000 | 19.69 |
| 10 % | 1.0000 | 6.05 | 1.0000 | 10.50 |
| 5 % | 1.0000 | 11.68 | 1.0000 | 4.79 |
| 3 % | 1.0000 | 19.01 | 1.0000 | 2.34 |
| 1 % | 1.0000 | 54.49 | 1.0000 | 0.52 |
| 0.1 % | 1.0000 | 442.00 | 1.0000 | 0.05 |

The graph walk gets slower as the filter gets tighter, because it keeps
walking until it has found `ef` *allowed* nodes; the exact scan gets faster.
They cross between 10 % and 5 %, so the default switches to the scan when a
filter allows 5 % of the index or less (`flat_below=0.05`). At 0.1 % the
difference is a factor of several thousand. (The walk never returned fewer
than 10 results in this test, because it does not give up early; it pays in
time instead.)

### Does the paper's neighbour-selection heuristic matter?

First 100,000 SIFT vectors, 1,000 queries, M=16, ef_construction=200, same
seed, with and without Algorithm 4 (`docs/results/sift100k_heuristic.json`):

| neighbour selection | recall@10 at ef=10 | ef=20 | ef=40 | ef=80 | ef=160 | mean layer-0 degree | unreachable nodes |
|---|---|---|---|---|---|---|---|
| heuristic (Algorithm 4) | 0.7967 | 0.9057 | 0.9667 | 0.9923 | 0.9988 | 19.75 | 0 |
| M closest (Algorithm 3) | 0.7341 | 0.8493 | 0.9367 | 0.9788 | 0.9945 | 24.98 | 4 |

The heuristic gives 3 to 6 points more recall at low `ef` (the gap narrows
to 0.4 points at ef=160) while using 21 % fewer links, and leaves no node
stranded. (Build times in that file
were taken at load average 60 and are not comparable.)

### Does encoding residuals help product quantization?

The PQ paper says to encode `vector - centroid` because residuals have less
energy. Measured on SIFT1M (codebooks trained on 65,536 vectors, error on
100,000 held-out vectors, 16 bytes per code,
`docs/results/sift1m_pq_residual.json`):

| what is encoded | mean squared reconstruction error |
|---|---|
| raw vectors | 10,709 |
| residuals, 16 cells | 12,185 |
| residuals, 256 cells | 11,217 |
| residuals, 1,000 cells | 10,520 |
| residuals, 4,096 cells | 9,929 |

On this data the benefit is small and appears only with many cells; with
few cells, residuals are *worse*, because one set of codebooks has to serve
residuals from differently shaped cells. I expected a clear win and did not
get one, so the code comments and this README say what was measured.

## How I know it is right

Recall can look fine while the code is wrong, so the checks go further.

1. **Exact search against someone else's answer.** `FlatIndex` is compared
   with the ground-truth files published with the data: recall 1.0000 on
   siftsmall (all 100 queries) and on the first 2,000 queries of SIFT1M and
   GloVe-100. Everything else is then compared with `FlatIndex`.
2. **Graph invariants** (`annlite/graphcheck.py`, run by `annlite verify`
   and on every load): no node exceeds its degree limit (2M on layer 0, M
   above), no self-links or duplicate links, every link points to a node
   that exists on that layer, a node on layer L is on every layer below,
   and the entry point is on the top layer. Reachability from the entry
   point is counted and reported.
3. **Property tests** (seeded random cases, `tests/test_properties.py`):
   IVF with every cell probed returns bit-identical ids and distances to
   exact search; a deleted id never comes back; a filtered search returns
   only allowed ids and as many as exist; save then load gives identical
   answers; the same seed gives a byte-identical file; flipping any single
   bit of an index file is detected.
4. **Planted bugs.** `annlite/bugs.py` holds 11 realistic mistakes that can
   be switched on one at a time, and `annlite mutants` runs a 12-check
   battery against each. If a planted bug survives, the command exits 1.
   This is how I know the tests can fail. Real output, 25 December 2026:

```text
with one planted bug switched on:
  caught  hnsw_no_backlinks: HNSW insert links the new node to its neighbours but not back
          by: hnsw graph invariants (degree, links, layers, entry point)
          -> slot 0 has no outgoing links on layer 0
  caught  hnsw_stale_entry: HNSW entry point is not moved up when a taller node arrives
          by: hnsw graph invariants (degree, links, layers, entry point)
          -> entry point is on layer 0 and the index says the top is 0, but the tallest node is on layer 3
  caught  hnsw_early_stop: HNSW layer search stops at the best result instead of the worst
          by: hnsw recall against exact search
          -> recall@10 at ef=64 is 0.333, expected at least 0.95
  caught  tombstone_leak: deleted vectors still come back from HNSW search
          by: deleted ids never returned; compact drops them
          -> hnsw: a deleted id came back from search
  caught  filter_after_topk: filter is applied after picking the top k instead of before
          by: deleted ids never returned; compact drops them
          -> hnsw: recall after delete is 0.790
  caught  ivf_probe_off_by_one: IVF search scans nprobe - 1 cells
          by: ivf with nprobe = nlist equals exact search
          -> IVF with nprobe = nlist returned different ids from exact search
  caught  ivf_wrong_cell: IVF add files every vector under its second-nearest centroid
          by: ivf vectors filed under their nearest centroid
          -> ivf: 800 vectors in rows 0..799 are not filed under their nearest centroid
  caught  pq_table_shifted: PQ distance table is read with the sub-vector index shifted by one
          by: pq table distance equals distance to decoded vector
          -> table distance 12.6586 differs from the distance to the decoded vector 20.9453
  caught  pq_encode_farthest: PQ encoder picks the farthest codeword instead of the nearest
          by: pq quantization error well below residual energy
          -> quantization error 504.088 is not well below residual energy 57.304
  caught  kmeans_empty_cells: k-means leaves empty clusters with a NaN centroid
          by: k-means survives empty clusters
          -> k-means produced a NaN centroid for an empty cluster
  caught  storage_skip_crc: index loader does not compare section checksums
          by: save/load round trip and bit flips detected
          -> flat: a flipped bit at byte 46102 was not detected

11 of 11 planted bugs caught; clean run passes
```

   A caveat: I wrote both the bugs and the checks, so this proves the checks
   are not vacuous, not that they catch every possible bug. Two of the
   planted bugs (`ivf_wrong_cell`, `hnsw_no_backlinks` on easy data) barely
   move recall, which is exactly why recall alone is not enough.
5. **Reference libraries**, as shown above.

**Bugs these checks found in my own code while building it:**

* Results changed between runs when two vectors were exactly the same
  distance from the query: `argpartition` picks arbitrarily among ties at
  the cut. The duplicate-vector test caught it; the shortlist now includes
  everything tied with the k-th score and ties are broken by slot number.
* Two HNSW indexes built with the same seed saved to *different* files. The
  unused cells of the link arrays held uninitialised memory, which was being
  written to disk. The byte-identical-file test caught it; unused cells are
  now always -1.
* After a failed `add` (wrong dimension halfway through a batch) the next
  automatic id was already advanced. The rollback test caught it.
* The first version of the file reader ignored the padding bytes between
  sections, so 480 of the 1,728 possible single-bit flips in a small test
  file went unnoticed (harmlessly, but unnoticed). The loader now requires
  padding to be zero and the file to end exactly where the last section
  ends, and the test asserts that all 1,728 flips are detected.

## How it works

Every index answers the same question: *which stored vectors are closest to
this query vector?* They differ in how much of the data they look at.

### 0. Exact search (`flat`): look at everything

```
query ──► distance to vector 0, vector 1, ... vector N-1 ──► keep the k smallest
```

One matrix-vector product gives all N distances. Always right, and the cost
grows in step with N. This is the ground truth the others are measured
against, and for a few thousand vectors it is also the fastest choice.

### 1. HNSW: a graph you can walk towards the answer

Each vector is a node linked to a few of its near neighbours. To search,
stand on some node, look at its neighbours, step to whichever is closest to
the query, repeat. That greedy walk reaches the query's neighbourhood after
touching a tiny part of the data.

```
layer 2      A ─────────────────────── B            few nodes, long links
             │                         │
layer 1      A ───── C ───── D ─────── B ── E       more nodes
             │       │       │         │    │
layer 0      A ─ f ─ C ─ g ─ D ─ h ─ i ─ B ─ E ─ j   every node, short links
                                   ▲
                                 query lands here
```

1. **Layers.** Every node is on layer 0. A random one in `M` is also on
   layer 1, one in `M²` on layer 2, and so on (`level = floor(-ln(U) / ln(M))`).
   Upper layers are sparse, so their links are long: they are the motorways.
2. **Search.** Start at the single entry point on the top layer. On each
   upper layer walk greedily to the closest node, then drop down a layer.
   On layer 0 run a wider search that keeps the best `ef` nodes seen so far
   instead of just one, and return the best `k` of them. `ef` is the
   recall-versus-speed knob at query time.
3. **Insert.** Find the new node's nearest neighbours on each of its layers
   with the same search (keeping `ef_construction` candidates), link it to
   `M` of them, and link them back. A node may hold at most `2M` links on
   layer 0 and `M` above; when a list overflows it is pruned.
4. **Which `M` to keep** is the subtle part. Keeping the `M` closest sounds
   right but lets every link point into the same tight cluster. The paper's
   heuristic keeps a candidate only if it is closer to the new node than to
   any neighbour already kept, so links spread out in different directions
   and clusters stay connected to each other.

### 2. IVF-Flat: sort the data into cells, open only a few

```
train:   k-means picks nlist centroids                ●   ●   ●   ●
add:     each vector goes into the list of its        │   │   │   │
         nearest centroid                            [..][..][..][..]
search:  find the nprobe centroids nearest the query, scan only their lists
```

A query scans about `nprobe / nlist` of the data. It misses a true neighbour
only when that neighbour sits in a cell that was not opened, which happens
near cell borders. `nprobe` is the knob; `nprobe = nlist` is exact search
again (a property the tests use).

### 3. IVF-PQ: the same cells, but each vector squeezed into a few bytes

A 128-dimension float vector is 512 bytes. Product quantization stores it in
16:

```
vector (128 floats)  ─► minus its cell's centroid ─► residual
residual             ─► cut into 16 pieces of 8 floats
each piece           ─► number (0..255) of the closest of 256 learned pieces
stored               ─► 16 bytes
```

To search without decompressing anything, the query builds a small table
once per cell: the distance from each of its 16 pieces to each of the 256
learned pieces. The distance to any stored vector is then 16 table look-ups
added together. The distances are approximate, so recall has a ceiling;
keeping the raw vectors as well (`--store-vectors`) and re-scoring the best
`rerank × k` candidates exactly removes most of that loss and gives back the
memory saving.

### 4. Deletes, filters and ids

* **Delete** sets a flag (a *tombstone*) on the vector's slot. Nothing moves.
  In HNSW a tombstoned node is still walked through, because its links are
  part of other nodes' paths; it just can never be returned.
  `annlite compact` writes a new index without the tombstoned vectors.
* **Filtered search** (`allow=` a list of ids, or a function) is applied
  *during* the search, never after it. Filtering after taking the top `k`
  returns too few results; that mistake is one of the planted bugs.
* For HNSW, a filter that allows only a few percent of the data makes the
  walk slow (it has to pass thousands of forbidden nodes) and unreliable.
  Below a cut-off (`flat_below`, default 5 %) annlite scans the allowed
  vectors directly, which is exact. The table above is the measurement
  behind that default.
* **Ids** are 64-bit integers. If you do not supply any they are 0, 1, 2, ...
  and no id table is stored.

### 5. The index file

```
┌────────┬─────────┬──────────┬─────────┬────────┬──────────────────────────┐
│ magic  │ version │ meta len │ section │ header │ metadata (JSON): type,   │
│ 8 bytes│  u32    │   u32    │ count   │ CRC-32 │ dim, metric, parameters  │
├────────┴─────────┴──────────┴─────────┴────────┴──────────────────────────┤
│ section table: name, dtype, shape, offset, length, CRC-32  (96 bytes each)│
├───────────────────────────────────────────────────────────────────────────┤
│ section data, each starting on a 64-byte boundary:                        │
│   vectors │ links0 │ cnt0 │ levels │ up_links │ ...                       │
└───────────────────────────────────────────────────────────────────────────┘
```

* One CRC-32 covers the header, metadata and section table; each section has
  its own. `load_index` checks all of them, then checks the structure (for
  HNSW: every link in range, degree limits, layer layout, entry point).
* Arrays are raw little-endian bytes read straight into NumPy. Nothing is
  unpickled, so opening a hostile file cannot run code, and every length is
  checked against the real file size before memory is allocated.
* Saving writes a temporary file, calls `fsync`, then renames it over the
  target. A crash mid-save leaves the old index intact.
* The same vectors, parameters and seed give a byte-identical file.

## Design decisions and trade-offs

**NumPy is the one runtime dependency.** A single 128-dimension distance in
pure Python takes about 10 microseconds; a million of them per query is not
an experiment anyone can run. NumPy turns "distance to 32 neighbours" into
one call. Nothing else is imported: no FAISS, no hnswlib, no SciPy.

**Flat arrays for the graph, not Python lists.** HNSW links live in one
`int32` array with a fixed-width row per node. That costs a little memory on
nodes with few links, but a node's neighbours are one slice, the whole graph
saves and loads as a block of bytes, and the invariant checker can verify a
million nodes with a handful of vectorised operations.

**Fast scores for shortlisting, careful arithmetic for the answer.** The
shortcut `|x|² - 2x·q` is what makes brute force one BLAS call, but it loses
precision for near-identical vectors. Every index uses it only to shortlist
and then recomputes the returned distances as `sum((x - q)²)`. The tests can
therefore assert that IVF with every cell probed returns *bit-identical*
ids and distances to brute force.

**Tombstones instead of in-place deletion.** Removing a node from an HNSW
graph means repairing every list that pointed at it. Tombstones make delete
O(1) and keep the graph valid; the costs are that space is not reclaimed and
that search slows down as tombstones pile up, until `compact` is run.

**Filter during the search, with an exact-scan escape hatch.** See above.

**Recall is counted by distance, not by id.** A returned vector is correct
if it is at least as close as the true k-th neighbour. Counting by id would
call a vector "wrong" when it is exactly tied with the listed one. This is
the definition ann-benchmarks uses (with a looser tolerance than here).

**Deterministic by construction.** HNSW levels come from a hash of
`(seed, slot)`; ties are broken by slot number; unused link cells are `-1`.
Same input, same file, on every run.

**Reachability is reported, not asserted.** The HNSW paper does not promise
that every node stays reachable, so the checker enforces the invariants that
must hold and counts the ones that need not.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | a check failed: corrupt index file, `verify` found a problem, recall below `--min-recall`, or a planted bug was not caught |
| 2 | usage error or unreadable input (bad flag value, missing file, malformed vectors, wrong dimension) |
| 130 | interrupted with Ctrl-C (no partial index file is left behind) |

Expected failures print one line to stderr, never a traceback.

## Limitations

Stated plainly, because knowing them is the point of building this:

* **Speed.** This is NumPy driving a Python loop. hnswlib and FAISS are C++
  with SIMD and beat it by the factors in the comparison table. The gap is
  largest for IVF-PQ: the table look-up that FAISS does with SIMD shuffles
  is a NumPy "gather" here, so in annlite IVF-PQ is *slower* per query than
  IVF-Flat and buys memory only. Building HNSW over a million vectors takes
  the better part of an hour on one core; hnswlib does it in minutes.
* **One writer, no concurrent readers.** No locks. `search` updates a
  scratch array, so even two searches on one index from two threads are not
  safe. A real system needs reader-writer coordination at the least.
* **Durability is per save.** `save` is atomic, but vectors added since the
  last `save` are lost in a crash. There is no write-ahead log.
* **The whole file is read into memory.** No memory-mapping, no on-disk
  search (no DiskANN-style layout), no sharding. The index must fit in RAM,
  and the practical ceiling in Python is a few million vectors.
* **HNSW deletes are tombstones.** Space is never reclaimed in place and
  `compact` on an HNSW index is a full rebuild. hnswlib can reuse deleted
  slots; production engines repair the graph around a deleted node.
* **Some HNSW nodes can become unreachable** (count reported above). There
  is no repair pass.
* **Filtering is by id only.** There is no metadata store and no payload
  index; the caller turns "category = shoes" into an id list or a function.
  The 5 % cut-off for switching to an exact scan is a fixed default measured
  on one data set, not a cost model.
* **Product quantization is the 2011 baseline.** 8-bit codes, plain k-means
  codebooks, no OPQ rotation, no 4-bit fast-scan, no polysemous codes, no
  precomputed tables. k-means starts from random samples (not k-means++),
  runs a fixed number of rounds and can settle in a poor local optimum.
* **Inner product on HNSW is best-effort.** Inner product is not a metric
  (a vector is not its own nearest neighbour), and the graph heuristics
  assume one. Cosine is fully supported; raw maximum-inner-product search on
  HNSW is tested only for agreement with brute force on small data.
* **CRC-32 detects accidents, not attacks.** Someone who edits the file on
  purpose can recompute the checksum. And a 32-bit checksum misses about one
  in four billion random multi-bit corruptions.
* **Defaults are simple.** The default `nlist` is the square root of the
  number of vectors (1,000 for a million). The FAISS guidelines suggest 4 to
  16 times that for this size; I did not tune it.
* **Benchmarks were run once, on a busy laptop.** No repeated runs, no
  error bars, and the load is described above. Recall figures do not depend
  on load; every timing does.
* **Not verified:** behaviour on big-endian machines (the code converts, but
  no such machine was available), Windows and Linux beyond what the CI
  matrix runs (all local runs were on macOS), and data sets above 1.2
  million vectors.

## Sources

Read while building this; every URL below was opened and returned the
content described on 25 December 2026.

* Yu. A. Malkov, D. A. Yashunin, "Efficient and robust approximate nearest
  neighbor search using Hierarchical Navigable Small World graphs", 2016.
  <https://arxiv.org/abs/1603.09320> (Algorithms 1 to 5; `mL = 1/ln(M)`;
  `Mmax0 = 2M`.) annlite follows Algorithm 4 without the optional
  `extendCandidates` and `keepPrunedConnections` steps, as hnswlib does.
* H. Jegou, M. Douze, C. Schmid, "Product quantization for nearest neighbor
  search", IEEE TPAMI 2011. <https://inria.hal.science/inria-00514462v2/document>
  (PQ, asymmetric distance computation, the IVFADC index with residuals.)
* hnswlib source, `hnswlib/hnswalg.h` and `ALGO_PARAMS.md`.
  <https://github.com/nmslib/hnswlib> (How a production implementation
  applies the heuristic and sizes layer 0.)
* FAISS source, `faiss/Clustering.cpp` and `faiss/impl/ClusteringHelpers.cpp`.
  <https://github.com/facebookresearch/faiss> (The empty-cluster split that
  `annlite/kmeans.py` copies.)
* FAISS wiki, "Guidelines to choose an index".
  <https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index>
* ann-benchmarks, `ann_benchmarks/plotting/metrics.py` and the data set list.
  <https://github.com/erikbern/ann-benchmarks> and <http://ann-benchmarks.com>
  (The distance-threshold definition of recall; the GloVe-100 file.)
* TEXMEX corpus, "Datasets for approximate nearest neighbor search".
  <http://corpus-texmex.irisa.fr/> (SIFT1M and siftsmall, the `.fvecs`,
  `.bvecs` and `.ivecs` formats.)

One URL failed: the FAISS wiki FAQ page timed out, so nothing here relies on
it.

## Project layout

```text
annlite/
  __init__.py      public names and __version__
  __main__.py      python -m annlite
  cli.py           argument parsing, subcommands, exit codes
  errors.py        UsageError, DataError, CorruptIndexError
  distance.py      l2 / cosine / inner product, fast and exact forms
  index.py         BaseIndex: ids, slots, tombstones, filters, save/load
  flat.py          exact search, tie-safe top-k
  hnsw.py          HNSW graph: insert, search, masked search
  graphcheck.py    HNSW invariants and reachability
  kmeans.py        Lloyd's k-means with empty-cluster repair
  ivf.py           inverted lists, IVF-Flat
  pq.py            product quantizer: train, encode, decode, tables
  ivfpq.py         IVF-PQ with optional exact re-ranking
  storage.py       the index file: sections, CRC-32, atomic write
  vecio.py         .fvecs / .bvecs / .ivecs / .npy readers and writers
  bench.py         recall, timing, memory accounting, report tables
  bugs.py          the 11 planted bugs
  selfcheck.py     the 12-check battery behind `annlite mutants`
tests/             369 tests; tests/data holds the 10K siftsmall slice
scripts/           benchmark scripts behind the README tables
  reproduce.sh         downloads the data and reruns everything
  compare_reference.py annlite against hnswlib and FAISS (dev only)
  filter_bench.py      graph walk against exact scan under a filter
  ablation_heuristic.py, pq_residual.py, convert_hdf5.py
examples/library_tour.py
docs/WALKTHROUGH.md    every file and key function, plus interview questions
docs/results/          raw JSON from the runs quoted above
```

## Running the tests

```sh
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                  # 369 tests, about 40 s on an idle laptop
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/annlite mutants            # the planted-bug run
.venv/bin/bandit -r annlite -ll
.venv/bin/pip-audit
```

The tests never touch the network; they use the 1.4 MB siftsmall slice in
`tests/data` (see `tests/data/README.md` for where it came from) and seeded
synthetic data. CI runs the same commands on Linux, macOS and Windows with
Python 3.11, 3.12 and 3.13, plus a recall gate (`annlite bench
--min-recall 0.99`) on the shipped data. To rerun the large benchmarks:
`pip install -e ".[dev,compare]"` then `sh scripts/reproduce.sh WORK_FOLDER`
(about 2.5 GB of disk and a few hours).

## License

MIT. See `LICENSE`.
