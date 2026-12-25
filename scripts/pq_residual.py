"""Does encoding the residual beat encoding the raw vector? Measure it.

    python scripts/pq_residual.py base.fvecs --out result.json

Trains a product quantizer three ways on the same sample and reports the mean
squared reconstruction error on vectors that were not used for training:
on raw vectors (no coarse quantizer), and on residuals for several ``nlist``.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from annlite import ProductQuantizer, vecio
from annlite.kmeans import assign, kmeans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--train", type=int, default=65536)
    ap.add_argument("--test", type=int, default=100_000)
    ap.add_argument("--pq-m", type=int, default=16)
    ap.add_argument("--nlist", default="16,256,1000,4096")
    ap.add_argument("--out")
    args = ap.parse_args()

    data = vecio.read_vectors(args.base, args.train + args.test + 200_000)
    rng = np.random.default_rng(0)
    order = rng.permutation(data.shape[0])
    coarse_train = data[order[: args.train + 200_000]]
    train = data[order[: args.train]]
    test = data[order[-args.test :]]
    energy = float(((test - test.mean(axis=0)) ** 2).sum(axis=1).mean())

    def error(pq: ProductQuantizer, x: np.ndarray) -> float:
        return float(((x - pq.decode(pq.encode(x))) ** 2).sum(axis=1).mean())

    rows = []
    raw = ProductQuantizer(data.shape[1], args.pq_m)
    raw.train(train, iters=20, seed=0)
    rows.append({"encoded": "raw vector", "nlist": None, "mse": round(error(raw, test), 1)})
    print(rows[-1], flush=True)
    for nlist in (int(v) for v in args.nlist.split(",")):
        centroids = kmeans(coarse_train, nlist, iters=20, seed=0)
        pq = ProductQuantizer(data.shape[1], args.pq_m)
        pq.train(train - centroids[assign(train, centroids)], iters=20, seed=0)
        residual = test - centroids[assign(test, centroids)]
        energy_left = round(float((residual**2).sum(axis=1).mean()), 1)
        rows.append({"encoded": "residual", "nlist": nlist, "mse": round(error(pq, residual), 1),
                     "residual_energy": energy_left})  # fmt: skip
        print(rows[-1], flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"pq_m": args.pq_m, "train": args.train, "test": args.test,
                       "test_variance": round(energy, 1), "rows": rows}, fh, indent=2)  # fmt: skip
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
