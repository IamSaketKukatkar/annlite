"""annlite: approximate nearest-neighbour vector search, written from the papers.

Four index types share one interface (add, delete, search, save, load):

* ``FlatIndex``     exact brute force, the ground truth
* ``HNSWIndex``     the layered graph of Malkov and Yashunin
* ``IVFFlatIndex``  k-means cells with exact vectors inside each cell
* ``IVFPQIndex``    k-means cells with product-quantized residuals
"""

from annlite.errors import AnnliteError, CorruptIndexError, DataError, UsageError
from annlite.flat import FlatIndex
from annlite.hnsw import HNSWIndex
from annlite.index import BaseIndex, load_index
from annlite.ivf import IVFFlatIndex
from annlite.ivfpq import IVFPQIndex
from annlite.pq import ProductQuantizer

__version__ = "0.1.0"

__all__ = [
    "AnnliteError",
    "BaseIndex",
    "CorruptIndexError",
    "DataError",
    "FlatIndex",
    "HNSWIndex",
    "IVFFlatIndex",
    "IVFPQIndex",
    "ProductQuantizer",
    "UsageError",
    "__version__",
    "load_index",
]
