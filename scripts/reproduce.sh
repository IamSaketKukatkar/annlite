#!/bin/sh
# Reproduces every table in the README. Needs about 2.5 GB of disk and, on a
# laptop, a few hours (building HNSW over a million vectors in Python is slow).
#
#   pip install -e ".[dev,compare]"
#   sh scripts/reproduce.sh /path/to/work-folder
#
# Downloads (public benchmark data, not part of this repository):
#   ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz          161 MB  SIFT1M
#   http://ann-benchmarks.com/glove-100-angular.hdf5            463 MB  GloVe-100
set -eu

WORK="${1:?usage: sh scripts/reproduce.sh WORK_FOLDER}"
OUT="docs/results"
mkdir -p "$WORK/sift" "$WORK/glove" "$WORK/idx" "$OUT"

# One BLAS thread, so "one query at a time on one thread" means what it says.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [ ! -f "$WORK/sift/sift_base.fvecs" ]; then
    curl -sS -o "$WORK/sift.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
    tar -xzf "$WORK/sift.tar.gz" -C "$WORK/sift" --strip-components 1
fi
if [ ! -f "$WORK/glove/base.npy" ]; then
    curl -sS -o "$WORK/glove.hdf5" http://ann-benchmarks.com/glove-100-angular.hdf5
    python scripts/convert_hdf5.py "$WORK/glove.hdf5" "$WORK/glove"
fi

SIFT="$WORK/sift/sift_base.fvecs $WORK/sift/sift_query.fvecs --gt $WORK/sift/sift_groundtruth.ivecs"
GLOVE="$WORK/glove/base.npy $WORK/glove/queries.npy --gt $WORK/glove/gt.npy --metric cosine"

# 1. HNSW alone over all 10,000 queries. This is the slow step: it builds the
#    graph (about an hour per data set) and leaves it in $WORK/idx for the rest.
annlite bench $SIFT --index hnsw --index-dir "$WORK/idx" --format json \
    -o "$OUT/sift1m_hnsw_10k_queries.json"
annlite bench $GLOVE --index hnsw --index-dir "$WORK/idx" --format json \
    -o "$OUT/glove100_hnsw_10k_queries.json"

# 2. Every index type: recall, speed and bytes per vector (first 2,000 queries;
#    exact search alone takes 13 ms per query at this size).
annlite bench $SIFT --index-dir "$WORK/idx" --queries-limit 2000 --format json \
    -o "$OUT/sift1m_bench.json"
annlite bench $GLOVE --index-dir "$WORK/idx" --queries-limit 2000 --format json \
    -o "$OUT/glove100_bench.json"

# 3. The same parameters in hnswlib and FAISS.
python scripts/compare_reference.py $SIFT --annlite-dir "$WORK/idx" --kinds hnsw \
    --out "$OUT/sift1m_compare_hnsw.json"
python scripts/compare_reference.py $SIFT --annlite-dir "$WORK/idx" --kinds ivf,ivfpq \
    --queries-limit 2000 --out "$OUT/sift1m_compare_ivf.json"
python scripts/compare_reference.py $GLOVE --annlite-dir "$WORK/idx" --kinds hnsw \
    --out "$OUT/glove100_compare_hnsw.json"
python scripts/compare_reference.py $GLOVE --annlite-dir "$WORK/idx" --kinds ivf,ivfpq \
    --queries-limit 2000 --out "$OUT/glove100_compare_ivf.json"

# 4. Filtered search on the SIFT1M HNSW index.
python scripts/filter_bench.py "$WORK"/idx/hnsw-l2-n1000000-*.ann \
    "$WORK/sift/sift_base.fvecs" "$WORK/sift/sift_query.fvecs" \
    --shares 0.5,0.2,0.1,0.05,0.03,0.01,0.001 --queries-limit 200 \
    --out "$OUT/sift1m_filter.json"

# 5. Selection heuristic on or off, first 100,000 SIFT vectors.
python scripts/ablation_heuristic.py "$WORK/sift/sift_base.fvecs" "$WORK/sift/sift_query.fvecs" \
    --limit 100000 --out "$OUT/sift100k_heuristic.json"

# 6. Build time with every library on one thread, first 100,000 SIFT vectors.
mkdir -p "$WORK/sift100k" "$WORK/idx100k"
python -c "import sys; from annlite import vecio; \
vecio.write_array(sys.argv[2], vecio.read_vectors(sys.argv[1], 100000))" \
    "$WORK/sift/sift_base.fvecs" "$WORK/sift100k/base.fvecs"
annlite gt "$WORK/sift100k/base.fvecs" "$WORK/sift/sift_query.fvecs" \
    -o "$WORK/sift100k/gt.ivecs" -k 100 --quiet
S100="$WORK/sift100k/base.fvecs $WORK/sift/sift_query.fvecs --gt $WORK/sift100k/gt.ivecs"
annlite bench $S100 --index hnsw --index-dir "$WORK/idx100k" --format json \
    -o "$OUT/sift100k_hnsw.json"
python scripts/compare_reference.py $S100 --annlite-dir "$WORK/idx100k" --kinds hnsw \
    --build-threads 1 --out "$OUT/sift100k_compare_hnsw_1thread.json"

# 7. PQ on residuals versus raw vectors.
python scripts/pq_residual.py "$WORK/sift/sift_base.fvecs" --out "$OUT/sift1m_pq_residual.json"

# 8. Planted bugs.
annlite mutants
