"""Convert an ann-benchmarks HDF5 file into the .npy files annlite reads.

Dev-only helper: needs ``h5py`` (``pip install -e ".[compare]"``). The package
itself never imports h5py.

    python scripts/convert_hdf5.py glove-100-angular.hdf5 out_dir/

Writes ``base.npy`` (the "train" set), ``queries.npy`` (the "test" set) and
``gt.npy`` (the "neighbors" table: true nearest row numbers per query).
"""

from __future__ import annotations

import os
import sys

import numpy as np


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    import h5py

    src, out = argv[1], argv[2]
    os.makedirs(out, exist_ok=True)
    with h5py.File(src, "r") as fh:
        for key, name, dtype in (
            ("train", "base.npy", np.float32),
            ("test", "queries.npy", np.float32),
            ("neighbors", "gt.npy", np.int32),
        ):
            arr = np.asarray(fh[key], dtype=dtype)
            np.save(os.path.join(out, name), arr, allow_pickle=False)
            print(f"{name}: shape {arr.shape}, dtype {arr.dtype}")
        print(f"distance attribute: {fh.attrs.get('distance')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
