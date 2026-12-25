# annlite walkthrough

This document explains every file in the project in plain English, in the
order that makes the ideas easiest to follow. It ends with five interview
questions and honest answers.

## The problem in one paragraph

A text or image model turns each document into a list of numbers, a
*vector* (128 numbers for SIFT, 100 for GloVe, 768 or more for modern text
models). Similar documents get vectors that are close together. "Find the 10
documents most similar to this question" therefore becomes "find the 10
stored vectors closest to this query vector". Doing that exactly means
comparing the query with every stored vector, which is too slow once there
are millions. An *approximate nearest-neighbour* (ANN) index looks at a small
part of the data and usually still finds the right answer. How often it does
is called **recall**; how fast it is, is **queries per second**. Everything in
this project is about trading one for the other and measuring the trade
honestly.

## Words used everywhere

| Word | Meaning |
|---|---|
| vector | a fixed-length list of float32 numbers |
| distance | one number per pair of vectors; smaller means more similar. Squared L2, `1 - cosine`, or minus the inner product |
| k | how many neighbours the caller wants (10 in the benchmarks) |
| recall@10 | of the 10 results returned, the share that really are among the 10 nearest |
| slot | row number of a vector inside an index, in insertion order, never reused |
| id | the caller's 64-bit name for a vector; equals the slot unless the caller chose its own ids |
| tombstone | a "deleted" flag on a slot; the data stays, but it can never be returned |

## Package files

### `annlite/errors.py`

Four exception classes. `UsageError` (a bad parameter or wrong shape),
`DataError` (an unreadable or malformed input file) and `CorruptIndexError`
(an index file failed a checksum or a structural check) all derive from
`AnnliteError`. The CLI catches them and prints one line; they never surface
as a traceback.

### `annlite/distance.py`

The arithmetic. Three things to know:

- `prepare(metric, x)`: for cosine, scale every vector to length 1 once, when
  it is added. After that, cosine similarity is just a dot product.
- `exact(metric, q, rows)`: the careful distance from one query to some rows.
  For L2 it computes `(row - q)` first and squares second.
- The fast shortcut `|x|² - 2·x·q + |q|²` lets one matrix product score a
  million rows, but it subtracts two big numbers and so loses digits when a
  row is very close to the query. The indexes use the shortcut only to pick
  a shortlist and then call `exact` on the shortlist. That is why every
  distance annlite returns is the true distance of that vector, which the
  tests check.

### `annlite/index.py`

`BaseIndex` holds everything the four index types share, so each feature is
written once:

- `add(vectors, ids=None)`: validates the input (shape, numbers only, no
  NaN), hands out slots, records ids, then calls the subclass hook
  `_add_slots`. If that raises (including Ctrl-C), the id bookkeeping is
  rolled back so the index is still usable.
- Ids: while ids are exactly 0, 1, 2, ... no table is kept (`_sequential`).
  The first custom id switches to a Python dict `id -> slot`, built lazily.
- `delete(ids)`: sets the tombstone flag. Nothing is moved.
- `_ok_mask(allow)`: turns "tombstones plus an optional filter" into one
  boolean array with an entry per slot. Every index type consults that mask
  *while* it searches, not afterwards. Filtering afterwards is a classic bug
  (you ask for 10, the filter removes 8, you get 2); it is one of the
  planted bugs.
- `search(queries, k, allow=None, **options)`: validates, loops over the
  queries calling the subclass hook `_search_one`, pads short results with
  id `-1` and distance `inf`.
- `save` / `_from_file` / `load_index`: collect metadata and arrays, hand
  them to `storage.py`; on load, run the cheap structural checks before
  returning the index.
- `top_k(slots, dists, k)`: the k smallest distances with ties broken by
  slot number, so the same question always gets the same answer.

### `annlite/flat.py`

`FlatIndex` is exact brute force: score all rows with one matrix product,
shortlist, re-score the shortlist exactly, sort. `exact_knn` does the same for
many queries at once in blocks and is what the benchmark uses as ground truth.
`shortlist()` keeps everything tied with the last shortlisted score, so a run
of equal distances is always resolved the same way.

### `annlite/hnsw.py`

The HNSW graph from Malkov and Yashunin's paper. Read the module docstring
first; then these functions, which map one-to-one onto the paper's
algorithms:

- `_level_for(slot)`: picks the node's top layer as
  `floor(-ln(U) * mL)` with `mL = 1 / ln(M)`. With `M = 16`, one node in 16
  reaches layer 1, one in 256 reaches layer 2, and so on. The random number
  comes from `(seed, slot)`, so levels are reproducible and survive a save
  and load without storing generator state.
- `_search_layer(q, entry, ef, level)` (Algorithm 2): the heart of HNSW.
  Two heaps: `cand` holds nodes whose neighbours have not been examined,
  nearest first; `res` holds the best `ef` nodes found, farthest on top. Pop
  the nearest candidate; if it is farther than the worst kept result, stop.
  Otherwise look at its unvisited neighbours, compute all their distances in
  one NumPy call, and push the ones that beat the worst result. "Visited" is
  an integer stamp per node compared with a counter, so nothing needs
  clearing between searches.
- `_greedy` : the `ef = 1` version used on upper layers: keep hopping to the
  closest neighbour until none is closer.
- `_select(slots, dists, m)` (Algorithms 3 and 4): choosing which candidates
  become links. The heuristic walks candidates from nearest to farthest and
  keeps one only if it is closer to the new node than to every candidate
  already kept. The test `test_heuristic_keeps_links_spread_out` shows the
  effect on a toy case: with two clusters, "M closest" links only into the
  near cluster and the heuristic keeps a bridge to the far one.
- `_insert(slot)` (Algorithm 1): greedy descent from the top layer down to
  the new node's level, then on each layer from there to 0: search with
  `ef_construction`, select `M` links, write them, and add the reverse link
  on every chosen neighbour (`_link_back`). If a neighbour is already full
  (`2M` links on layer 0, `M` above), its list plus the newcomer is
  re-selected with the same rule.
- `_search_one` (Algorithm 5): greedy descent to layer 1, then
  `_search_layer` on layer 0 with the caller's `ef`.
- `_search_layer0_masked`: the same search when tombstones or a filter are in
  play. Forbidden nodes are still walked through (they keep the graph
  connected) but only allowed nodes enter the result heap.
- The `flat_below` cut-off in `_search_one`: when a filter allows only a few
  percent of the data, walking the graph wades through thousands of
  forbidden nodes. Below the cut-off (5 % by default, measured in the
  README) the allowed vectors are scanned directly, which is exact.
- `_unlink_from`: undoes a half-finished `add`.

Storage is flat integer arrays, not Python lists: `_links0[slot]` is a row
of up to `2M` neighbour slots, `_cnt0[slot]` says how many are used, unused
cells hold `-1`. Upper layers live in `_up_links`, where a node with level
`L` owns `L` consecutive rows starting at `_up_off[slot]`.

### `annlite/graphcheck.py`

`check_hnsw(index)` verifies the graph from its raw arrays with vectorised
NumPy: degree limits, links in range, no self-links, no duplicate links,
upper-layer links only to nodes that live on that layer, the row layout
matching the levels, the entry point on the top layer, and every node having
at least one outgoing link. With `deep=True` it also does a breadth-first
walk from the entry point on every layer and counts the nodes it reaches.
Reachability is *reported*, not enforced: the paper's pruning rule can remove
a node's last incoming link, and the README shows the measured count on real
data. `load_index` runs the cheap half of this check on every file it opens.

### `annlite/kmeans.py`

Lloyd's algorithm: assign every point to its nearest centre, move every
centre to the mean of its points, repeat. `assign` does step one in blocks
with one matrix product each. `_means` does step two with a sort and
`np.add.reduceat` instead of a Python loop. Empty clusters are refilled by
splitting the largest cluster with a tiny nudge (the approach FAISS uses).
Starting points are random samples of the data, not k-means++.

### `annlite/ivf.py`

- `InvertedLists`: `nlist` growable lists that all hold the same named
  columns (slots plus vectors, or slots plus codes). `append` groups a batch
  by cell with one sort. `concat`/`load` turn the lists into one big array
  for the file and back into per-list views.
- `_IVFBase`: training (`train`), assigning vectors to cells (`_cells_for`),
  choosing cells to scan (`_probe`: nearest centroids first), and the
  invariants (`_check_lists`: every slot filed exactly once, sizes add up,
  centroids finite).
- `IVFFlatIndex._search_one`: for each probed cell, one matrix-vector
  product scores the whole list; scores are concatenated, shortlisted and
  re-scored exactly.
- `misfiled`: checks that every stored vector really sits under its nearest
  centroid. That catches the planted bug `ivf_wrong_cell`, which no recall
  test with `nprobe = nlist` could see.

### `annlite/pq.py`

`ProductQuantizer`: cut a vector into `m` parts, learn 256 typical parts per
position with k-means (`train`), store one byte per position (`encode`).
`table_l2(q)` builds the `m × 256` table of distances from the query's parts
to all codebook entries; `adc(table, codes)` adds up `m` table entries per
stored vector. `decode` rebuilds the approximate vector.

### `annlite/ivfpq.py`

`IVFPQIndex` is IVF where each list holds PQ codes of the *residual*
(`vector - its cell's centroid`). Search: pick cells, and for each one build
the table for `query - centroid` and sum look-ups. For inner product the
table does not depend on the cell, so one table serves all of them. With
`store_vectors=True` the raw vectors are kept too and `rerank=r` re-scores
the best `r × k` candidates exactly.

### `annlite/storage.py`

The file format: a fixed header, a JSON metadata block, a table describing
each array (name, type, shape, offset, length, CRC-32), then the arrays. The
header, metadata and table share one CRC; every array has its own. Reading
checks every length against the real file size *before* allocating, reads
raw bytes straight into NumPy arrays (nothing is unpickled), and compares
checksums. Writing goes to a temporary file, `fsync`, then `os.replace`, so
a crash leaves the old file or the new one.

### `annlite/vecio.py`

Readers and writers for the TEXMEX `.fvecs` / `.bvecs` / `.ivecs` layout and
for `.npy`. Every reader checks the file size against the layout first and
raises a one-line `DataError` on anything odd (wrong record size, mixed
dimensions, NaN, a folder instead of a file).

### `annlite/bench.py`

`run_bench` builds (or loads from `--index-dir`) each index, sweeps the
search knob (`ef` for HNSW, `nprobe` for IVF), and for every setting measures
recall against the ground truth and the time per query, one query at a time
on one thread. `recall_at_k` counts a returned vector as correct when it is
at least as close as the true k-th neighbour, so equal-distance ties are not
punished. The memory table is the saved file size divided by the number of
vectors, plus the Python and NumPy heap measured with `tracemalloc` after
loading the file.

### `annlite/bugs.py` and `annlite/selfcheck.py`

`bugs.py` lists 11 deliberate mistakes, each guarded by `bugs.on("name")` at
the one place in the code where that mistake would live. Nothing turns them
on in normal use. `selfcheck.run_battery` runs 12 property checks over all
index types; `run_mutants` switches on one bug at a time and requires at
least one check to fail. This is mutation testing done by hand: it proves the
checks are able to fail.

### `annlite/cli.py`

`argparse` front end with ten subcommands. Every numeric flag has a range
check that turns a bad value into a usage error (exit code 2). `main` maps
exceptions to exit codes: corrupt index 1, usage or unreadable input 2,
Ctrl-C 130.

## Scripts (dev-only, not part of the package)

| Script | Purpose |
|---|---|
| `scripts/convert_hdf5.py` | turn an ann-benchmarks `.hdf5` file into `.npy` files (needs h5py) |
| `scripts/compare_reference.py` | run hnswlib and FAISS on the same data with the same parameters |
| `scripts/filter_bench.py` | filtered search: graph walk versus exact scan at several selectivities |
| `scripts/ablation_heuristic.py` | HNSW built with and without the selection heuristic |
| `scripts/pq_residual.py` | reconstruction error of PQ on raw vectors versus residuals |
| `scripts/reproduce.sh` | the exact commands behind every table in the README |

## Tests

| File | What it pins down |
|---|---|
| `test_distance.py` | distances against float64 references; SIFT L2 arithmetic is exact |
| `test_vecio.py` | real TEXMEX files, round trips, every kind of malformed file |
| `test_storage.py` | round trip, atomic replace, every single bit flip in a small file, truncation, hostile headers |
| `test_flat.py` | exact search reproduces the published SIFT ground truth; ties; padding |
| `test_kmeans_pq.py` | k-means behaviour and empty clusters; PQ encode/decode/table arithmetic |
| `test_hnsw.py` | recall against published ground truth, invariants on real data, level distribution, determinism, rollback, and each invariant violated on purpose |
| `test_ivf.py` | `nprobe = nlist` is exact, lists partition the data, training rules, IVF-PQ arithmetic and re-ranking |
| `test_index_common.py` | the same 25 behaviours for all four index types: ids, deletes, filters, save/load, compact, metrics, bad input |
| `test_properties.py` | random sequences of add/delete/reload/compact/filter compared with a dict model; bit flips in real index files |
| `test_mutants.py` | every planted bug is caught, by the check written for it |
| `test_bench.py`, `test_cli.py` | the benchmark report and every CLI command, flag and exit code |

## Five interview questions

**1. Why does HNSW need layers? Would one graph not do?**

One graph (the earlier NSW design) works, but the greedy walk starts at an
arbitrary node and needs many short hops to cross the data set, and it tends
to get funnelled through a few highly connected hubs. The upper layers hold
an exponentially thinning sample of the nodes, so links there are long. A
search first takes a few long hops on the sparse top layers to get into the
right region, then refines on layer 0. Because each layer keeps one node in
`M` of the layer below, the number of layers grows with `log(N)`, and that
is where the roughly logarithmic search cost comes from. In this project you
can see it in the `nodes_per_layer` statistic that `annlite verify` prints.

**2. Your HNSW found some nodes that cannot be reached from the entry point.
Is that a bug?**

No, and I checked rather than assumed. The neighbour-selection heuristic
prunes a full neighbour list whenever a new node links in, and nothing in
the paper's algorithm makes sure the pruned node keeps at least one incoming
link. So a node can end up with outgoing links but no incoming ones. The
checker separates hard invariants (degree bounds, valid links, layer
membership, entry point), which must hold and which `load_index` enforces,
from reachability, which it counts and reports. The README gives the real
count for SIFT1M. Such a node can never be returned by a graph search, so it
costs a tiny amount of recall; production systems either accept that or add
a repair pass. I did not add one, and I say so in the limitations.

**3. When would you pick IVF-PQ over HNSW?**

When memory is the constraint. HNSW must keep the full vectors plus about
`2M` links per node: on SIFT that is 512 bytes of vector and roughly 140
bytes of graph. IVF-PQ keeps 16 bytes of codes per vector here, about 20
times less in total, so a data set that needs a large machine as HNSW fits
in RAM on a small one. The price is recall: PQ distances are approximate, so
without re-ranking the recall has a ceiling well below 1 (the README table
shows it). The usual fix is to fetch more candidates than needed and
re-score them with the exact vectors, which can live on disk. HNSW wins when
the vectors fit in memory and you want high recall at low latency.

**4. How do you know the benchmark numbers are right?**

Three independent checks. First, the exact search is compared with the
ground-truth file published with the data set, which was computed by other
people's code; they agree on every query. Second, the approximate indexes
are compared with hnswlib and FAISS at the same parameters: HNSW recall
lands within one point of both at every setting on both data sets, which
would not happen if my graph construction were subtly wrong. IVF and IVF-PQ
match FAISS within a point on SIFT1M; on GloVe they differ by a few points
in both directions (different k-means), and the README shows that too. Third, the planted bugs:
eleven realistic mistakes, each caught by the test battery, so I know the
tests can fail. What I do not claim is speed. The reference libraries are C++
with SIMD and are many times faster; the table says by how much.

**5. What would you change to make this production-ready?**

Four things, in order. (1) Move the two hot loops, the HNSW layer search and
the PQ table look-up, out of Python; a small C or Rust extension would
recover most of the gap to hnswlib. (2) Concurrency: today one writer and no
concurrent readers; a real index needs lock-free reads during writes or at
least a reader-writer lock, and a write-ahead log so that an `add` survives a
crash without rewriting the whole file. (3) Memory-map the file instead of
reading it, so opening a large index is instant and the page cache decides
what stays in RAM. (4) Deletes: tombstones never free space, and compacting
an HNSW index is a full rebuild; a production system repairs the
neighbourhood of a deleted node in place. None of this is hidden: it is the
limitations section of the README.
