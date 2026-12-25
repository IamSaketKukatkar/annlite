"""Seeded random-operation tests: an index must always agree with a plain model.

The model is a Python dict ``id -> vector``. After every step the index is
compared with a brute-force search over the model in float64.
"""

import numpy as np
import pytest

from annlite import load_index
from tests.conftest import KINDS, full, make_index


def _model_search(model: dict, q: np.ndarray, k: int, allowed=None):
    ids = np.array(sorted(i for i in model if allowed is None or i in allowed), dtype=np.int64)
    if ids.size == 0:
        return ids, np.empty(0)
    vecs = np.stack([model[int(i)] for i in ids]).astype(np.float64)
    d = ((vecs - q.astype(np.float64)) ** 2).sum(axis=1)
    order = np.lexsort((ids, d))[:k]
    return ids[order], d[order]


def _check_against_model(kind, index, model, queries, k, allowed=None):
    found, dists = index.search(queries, k, allow=allowed, **full(kind))
    live = set(model) if allowed is None else set(model) & set(allowed)
    hits = total = 0
    for i, q in enumerate(queries):
        want_ids, want_d = _model_search(model, q, k, None if allowed is None else set(allowed))
        got = found[i][found[i] >= 0]
        # 1. only live, allowed ids; no duplicates; padding only at the end
        assert set(got.tolist()) <= live
        assert len(set(got.tolist())) == len(got)
        assert (found[i][len(got) :] == -1).all()
        # 2. the distance reported for an id is its true distance
        true_d = np.array([((model[int(j)] - q) ** 2).sum() for j in got])
        assert np.allclose(dists[i][: len(got)], true_d, rtol=1e-5)
        assert (np.diff(dists[i][: len(got)]) >= 0).all()
        # 3. exact index types return exactly the model's answer
        if kind in ("flat", "ivf"):
            assert np.array_equal(got, want_ids)
        hits += len(set(got.tolist()) & set(want_ids.tolist()))
        total += len(want_ids)
    if total:
        assert hits / total >= 0.9
    assert index.check()["errors"] == []
    assert len(index) == len(model)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_add_delete_reload_compact_matches_model(kind, seed, small, sift_queries, tmp_path):
    rng = np.random.default_rng(seed)
    pool = small[rng.permutation(len(small))]
    index = make_index(kind, pool[:300])
    model = {i: pool[i] for i in range(300)}
    cursor = 300
    path = str(tmp_path / "prop.ann")
    queries = sift_queries[:12]
    for _step in range(14):
        op = rng.choice(["add", "add_ids", "delete", "reload", "compact", "filter"])
        if op == "add":
            n = int(rng.integers(1, 40))
            for ident, vec in zip(
                index.add(pool[cursor : cursor + n]).tolist(), pool[cursor:], strict=False
            ):
                model[ident] = vec
            cursor += n
        elif op == "add_ids":
            n = int(rng.integers(1, 10))
            ids = rng.choice(10**9, size=n, replace=False) + 10**6
            index.add(pool[cursor : cursor + n], ids=ids)
            for ident, vec in zip(ids.tolist(), pool[cursor:], strict=False):
                model[ident] = vec
            cursor += n
        elif op == "delete" and len(model) > 60:
            gone = rng.choice(sorted(model), size=int(rng.integers(1, 50)), replace=False)
            assert index.delete(gone) == len(gone)
            for ident in gone.tolist():
                del model[ident]
        elif op == "reload":
            index.save(path)
            index = load_index(path)
        elif op == "compact":
            index = index.compact()
        elif op == "filter":
            allowed = rng.choice(sorted(model), size=max(5, len(model) // 3), replace=False)
            _check_against_model(kind, index, model, queries, 5, allowed.tolist())
        _check_against_model(kind, index, model, queries, 8)


@pytest.mark.parametrize("kind", KINDS)
def test_search_does_not_change_the_index(kind, built, sift_queries, tmp_path):
    a, b = str(tmp_path / "before.ann"), str(tmp_path / "after.ann")
    built[kind].save(a)
    built[kind].search(sift_queries, 10, allow=range(0, 2000, 3), **full(kind))
    built[kind].search(sift_queries, 10, **full(kind))
    built[kind].save(b)
    with open(a, "rb") as fa, open(b, "rb") as fb:
        assert fa.read() == fb.read()


@pytest.mark.parametrize("kind", KINDS)
def test_batch_search_equals_one_query_at_a_time(kind, built, sift_queries):
    batch = built[kind].search(sift_queries[:30], 7, **full(kind))
    for i in range(30):
        one = built[kind].search(sift_queries[i], 7, **full(kind))
        assert np.array_equal(one[0][0], batch[0][i]) and np.array_equal(one[1][0], batch[1][i])


@pytest.mark.parametrize("kind", KINDS)
def test_random_bit_flips_in_real_index_files_are_detected(kind, built, sift_queries, tmp_path):
    from annlite import CorruptIndexError

    path, bad = str(tmp_path / "ok.ann"), str(tmp_path / "bad.ann")
    built[kind].save(path)
    want = built[kind].search(sift_queries[:10], 5, **full(kind))
    blob = bytearray(open(path, "rb").read())
    rng = np.random.default_rng(99)
    detected = 0
    for _ in range(25):
        pos, bit = int(rng.integers(0, len(blob))), 1 << int(rng.integers(0, 8))
        blob[pos] ^= bit
        with open(bad, "wb") as fh:
            fh.write(blob)
        blob[pos] ^= bit
        try:
            got = load_index(bad).search(sift_queries[:10], 5, **full(kind))
        except CorruptIndexError as exc:
            detected += 1
            assert "checksum" in str(exc)
            continue
        # not detected: must be padding, and answers must be unchanged
        assert blob[pos] == 0
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    assert detected >= 24
