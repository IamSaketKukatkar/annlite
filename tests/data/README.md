# Test data

Real data, not generated:

| File | What it is |
|---|---|
| `siftsmall_base.bvecs` | The 10,000 base vectors of ANN_SIFT10K ("siftsmall"), 128 dimensions. The original file stores the values as float32; every value is a whole number from 0 to 255, so they are stored here as one byte each (1.3 MB instead of 5.2 MB). The conversion is lossless and is checked by `tests/test_vecio.py`. |
| `siftsmall_query.fvecs` | The 100 query vectors, byte-for-byte as published. |
| `siftsmall_groundtruth.ivecs` | The published 100 true nearest neighbours of each query, byte-for-byte as published. The tests compare annlite's exact search against this file. |

Source: the TEXMEX corpus, <http://corpus-texmex.irisa.fr/>, file
`siftsmall.tar.gz` (SHA-256
`b8f1e59b20319ac44279d5251706909dd3a5b8ca5ce2a11ddb1e73902252770e`,
downloaded 2026-12-25). The corpus page states that its authors, Laurent
Amsaleg and Hervé Jégou, "have waived all copyright and related or
neighboring rights" to the datasets.
