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

# 1. Recall versus speed and bytes per vector, SIFT1M (all 10,000 queries).
annlite bench $SIFT --index-dir "$WORK/idx" --format json -o "$OUT/sift1m_bench.json"
annlite bench $SIFT --index-dir "$WORK/idx" -o "$OUT/sift1m_bench.txt"

# 2. The same parameters in hnswlib and FAISS.
python scripts/compare_reference.py $SIFT --annlite-dir "$WORK/idx" \
    --out "$OUT/sift1m_compare.json" | tee "$OUT/sift1m_compare.txt"

# 3. GloVe-100 (cosine).
annlite bench $GLOVE --index-dir "$WORK/idx" --format json -o "$OUT/glove100_bench.json"
annlite bench $GLOVE --index-dir "$WORK/idx" -o "$OUT/glove100_bench.txt"
python scripts/compare_reference.py $GLOVE --annlite-dir "$WORK/idx" \
    --out "$OUT/glove100_compare.json" | tee "$OUT/glove100_compare.txt"

# 4. Filtered search on the SIFT1M HNSW index.
python scripts/filter_bench.py "$WORK"/idx/hnsw-l2-n1000000-*.ann \
    "$WORK/sift/sift_base.fvecs" "$WORK/sift/sift_query.fvecs" \
    --out "$OUT/sift1m_filter.json" | tee "$OUT/sift1m_filter.txt"

# 5. Selection heuristic on or off, first 100,000 SIFT vectors.
python scripts/ablation_heuristic.py "$WORK/sift/sift_base.fvecs" "$WORK/sift/sift_query.fvecs" \
    --limit 100000 --out "$OUT/sift100k_heuristic.json"

# 6. PQ on residuals versus raw vectors.
python scripts/pq_residual.py "$WORK/sift/sift_base.fvecs" --out "$OUT/sift1m_pq_residual.json"

# 7. Planted bugs.
annlite mutants --quiet | tee "$OUT/mutants.txt"
