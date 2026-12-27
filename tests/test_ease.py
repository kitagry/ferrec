import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix

X = csr_matrix([[2, 0, 1, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 3, 0], [0, 1, 0, 2, 0]])


def ridge():
    x = (X.toarray() > 0).astype(float)
    weights = np.zeros((5, 5))
    for j in range(5):
        keep = np.arange(5) != j
        a = np.vstack((x[:, keep], np.sqrt(0.5) * np.eye(4)))
        weights[keep, j] = np.linalg.lstsq(a, np.r_[x[:, j], np.zeros(4)], rcond=None)[
            0
        ]
    return weights


def test_ridge():
    m = cp.fit_ease(X, regularization=0.5)
    assert isinstance(m, cp.EaseModel)
    assert m.weights.dtype == np.float64
    np.testing.assert_allclose(m.weights, ridge(), atol=1e-14)
    np.testing.assert_array_equal(m.weights.diagonal(), 0)


def test_new_history():
    m = cp.fit_ease(X, regularization=0.5)
    histories = csr_matrix(
        [[2, 0, 0, 0, 0], [2, 0, 0, 7, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]
    )
    batch = m.recommend_batch(histories)
    assert len(batch) == 4
    for i, (ids, scores) in enumerate(batch):
        row = histories[i]
        single = m.recommend(row)
        np.testing.assert_array_equal(single[0], ids)
        np.testing.assert_array_equal(single[1], scores)
        expected = ridge()[row.indices].sum(axis=0)
        unseen = [j for j in range(5) if j not in row.indices]
        ranked = sorted(unseen, key=lambda j: -expected[j])
        np.testing.assert_array_equal(ids, ranked)
        np.testing.assert_allclose(scores, expected[ranked], atol=1e-14)
        assert ids.dtype == np.int64 and scores.dtype == np.float64
    assert m.recommend_batch(csr_matrix((0, 5))) == []
    assert m.recommend(histories[0], k=0)[0].size == 0


def test_tie_across_cutoff():
    m = cp.fit_ease(csr_matrix(np.eye(5)), regularization=1)
    x = csr_matrix([[1, 0, 0, 0, 0]] * 257)
    for ids, scores in m.recommend_batch(x, k=2):
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(scores, 0)


def test_duplicates():
    x = csr_matrix(
        ([128, 128, 1, 3], [2, 2, 0, 1], [0, 3, 4]), shape=(2, 3), dtype=np.uint8
    )
    x.data.flags.writeable = False
    m = cp.fit_ease(x, regularization=1)
    simple = csr_matrix([[1, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(
        m.weights, cp.fit_ease(simple, regularization=1).weights
    )
    np.testing.assert_array_equal(m.recommend(x[0])[0], [1])
    np.testing.assert_array_equal(x.indices, [2, 2, 0, 1])


@pytest.mark.parametrize("v", [True, 0, -1, np.nan, np.inf, 1j, None, "1"])
def test_reg(v):
    with pytest.raises((TypeError, ValueError)):
        cp.fit_ease(X, regularization=v)


@pytest.mark.parametrize("v", [0, -1, np.nan, np.inf])
def test_events(v):
    m = cp.fit_ease(X, regularization=1)
    row = X[0].astype(float)
    row.data[0] = v
    with pytest.raises(ValueError):
        cp.fit_ease(row, regularization=1)
    with pytest.raises(ValueError):
        m.recommend(row)


def test_invalid():
    m = cp.fit_ease(X, regularization=1)
    for invalid in (
        X.tocsc(),
        X.toarray(),
        csr_matrix((0, 5)),
        csr_matrix((3, 0)),
        csr_matrix((2, 5)),
    ):
        with pytest.raises((TypeError, ValueError)):
            cp.fit_ease(invalid, regularization=1)
    for k in (-1, 1.2, True):
        with pytest.raises((TypeError, ValueError)):
            m.recommend(X[0], k=k)
    row = X[0].copy()
    row.indices[0] = 5
    for invalid in (X, X[0, :4], row, X[0].tocsc()):
        with pytest.raises((ValueError, TypeError)):
            m.recommend(invalid)


@pytest.mark.parametrize(
    "weights",
    [np.zeros((2, 3)), np.zeros((3, 2)), np.zeros((0, 0)), np.array([[np.nan]])],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        cp.EaseModel(weights)


@pytest.mark.parametrize("k", [0, 1, 10, 32, 33, 1000, 2**80])
def test_exact_history_scores(k):
    rng = np.random.default_rng(14)
    weights = rng.standard_normal((67, 67))
    weights[:, 3:6] = weights[:, 2:3]
    weights[:, 6] = 0
    rows = csr_matrix((rng.random((259, 67)) < 0.35).astype(np.float32))
    model = cp.EaseModel(weights)
    batch = model.recommend_batch(rows, k)
    assert len(batch) == 259
    for row, (ids, scores) in zip(rows, batch, strict=True):
        expected = np.zeros(67)
        for j in row.indices:
            expected += weights[j]
        order = np.argsort(-expected, kind="stable")
        order = order[~np.isin(order, row.indices)][:k]
        np.testing.assert_array_equal(ids, order)
        np.testing.assert_array_equal(scores, expected[order])
        single = model.recommend(row, k)
        np.testing.assert_array_equal(ids, single[0])
        np.testing.assert_array_equal(scores, single[1])


@pytest.mark.parametrize("layout", ["C", "F", "stride"])
def test_live_weights(tmp_path, layout):
    base = np.zeros((6, 6))
    w = {
        "C": base[:3, :3].copy(),
        "F": base[:3, :3].T.copy(order="F"),
        "stride": base[::-2, ::2],
    }[layout]
    m = cp.EaseModel(w)
    h = csr_matrix([[1, 0, 0]], dtype=np.float32)
    np.testing.assert_array_equal(m.recommend(h, 1)[0], [1])
    w[0, 2] = 5
    np.testing.assert_array_equal(m.recommend(h, 1), [[2], [5]])
    m.weights[0, 1] = 6
    path = tmp_path / "weights.npy"
    np.save(path, m.weights)
    restored = cp.EaseModel(np.load(path, mmap_mode="r"))
    np.testing.assert_array_equal(restored.recommend(h), [[1, 2], [6, 5]])
    h.indices[0] = 2
    np.testing.assert_array_equal(m.recommend(h, 1), [[0], [0]])


def test_float32_duplicates_and_errors():
    m = cp.EaseModel(np.arange(16.0).reshape(4, 4))
    h = csr_matrix(
        (np.ones(4, dtype=np.float32), [3, 1, 1, 2], [0, 3, 3, 4]), shape=(3, 4)
    )
    np.testing.assert_array_equal(m.recommend_batch(h)[0], [[2, 0], [20, 16]])
    np.testing.assert_array_equal(m.recommend_batch(h)[1][0], np.arange(4))
    for v in (-1, 0, np.inf, np.nan):
        bad = h.copy()
        bad.data[-1] = v
        with pytest.raises(ValueError):
            m.recommend_batch(bad, 0)
    h.indptr[1] = 4
    with pytest.raises(ValueError):
        m.recommend_batch(h)


def test_native_upper_gram():
    x = csr_matrix([[1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 0, 1]], dtype=float)
    out = np.zeros((4, 4))
    cp._native.ease_gram(x.indptr, x.indices, out)
    np.testing.assert_array_equal(np.triu(out.T), np.triu((x.T @ x).toarray()))
    with pytest.raises(ValueError):
        cp._native.ease_gram(x.indptr, x.indices, np.zeros((2, 2)))


@pytest.mark.parametrize(
    "value",
    [
        np.nextafter(0.0, 1.0),
        np.finfo(float).max,
        np.uint64(2**64 - 1),
        np.int64(2**62),
        True,
    ],
)
def test_ease_positive_types(value):
    model = cp.EaseModel(np.array([[0.0, 4.0, 3.0], [1.0, 0.0, 2.0], [1.0, 2.0, 0.0]]))
    h = csr_matrix(([value], [0], [0, 1]), shape=(1, 3))
    np.testing.assert_array_equal(model.recommend(h), [[1, 2], [4.0, 3.0]])
    h.data[0] = 0
    with pytest.raises(ValueError):
        model.recommend(h)


def test_sparse_batch():
    weights = np.zeros((1025, 1025))
    weights[[0, 257, 1024], 511] = [1e16, -1e16, 1.0]
    rows = csr_matrix((np.ones(3), ([7] * 3, [1024, 0, 257])), shape=(8, 1025))
    m = cp.EaseModel(weights)
    batch = m.recommend_batch(rows, 1)
    np.testing.assert_array_equal(batch[0], [[0], [0]])
    np.testing.assert_array_equal(batch[7], [[511], [1]])


@pytest.mark.parametrize("cls", [cp.EaseModel, cp.RP3BetaModel])
@pytest.mark.parametrize("users", [7, 8, 255, 256, 257])
def test_history_order_at_block_boundaries(cls, users):
    n = 259
    weights = np.zeros((n, n))
    weights[:4, 4:] = np.array([1e16, 1, -1e16, 1])[:, None]
    weights[3, -1] = 2
    model = cls(weights)
    ids = np.tile([2, 0, 3, 2, 1], users)
    x = csr_matrix((np.ones(ids.size), ids, np.arange(users + 1) * 5), (users, n))
    for result in [model.recommend(x[0], 3), *model.recommend_batch(x, 3)]:
        np.testing.assert_array_equal(result[0], [258, 4, 5])
        np.testing.assert_array_equal(result[1], [2, 1, 1])


def test_overflow_in_excluded_scores():
    weights = np.zeros((3, 3))
    weights[:2, 0] = np.finfo(float).max
    model = cp.EaseModel(weights)
    x = csr_matrix(np.tile([1, 1, 0], (8, 1)))
    with pytest.raises(ValueError):
        model.recommend_batch(x, 1)
    assert all(not len(ids) for ids, _ in model.recommend_batch(x, 0))
    assert not len(model.recommend(csr_matrix([[1, 1, 1]]))[0])


@pytest.mark.parametrize("users,total", [(7, 32), (8, 31), (8, 32), (8, 33), (8, 96)])
def test_sparse_batch_cutoff(users, total):
    rng = np.random.default_rng(7)
    model = cp.EaseModel(rng.standard_normal((32, 32)))
    ptr = np.linspace(0, total, users + 1, dtype=np.int32)
    ids = np.concatenate([np.arange(size) for size in np.diff(ptr)])
    x = csr_matrix((np.ones(total), ids, ptr), shape=(users, 32))
    for row, (indices, scores) in zip(x, model.recommend_batch(x), strict=True):
        expected, values = model.recommend(row)
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(scores, values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_single_history_validation(dtype):
    ids = np.array([3, 1, 1], dtype=np.int32)
    values = np.ones(3, dtype=dtype)
    weights = np.eye(5)
    assert cp._native.ease_one(ids, values, weights, 2) == ([0, 2], [0.0, 0.0])
    with pytest.raises((ValueError, TypeError)):
        cp._native.ease_one(
            ids, values.astype(values.dtype.newbyteorder("S")), weights, 2
        )
    with pytest.raises(ValueError):
        cp._native.ease_one(ids, values[:2], weights, 2)
    for invalid in (0.0, -1.0, np.nan, np.inf):
        values[0] = invalid
        with pytest.raises(ValueError):
            cp._native.ease_one(ids, values, weights, 0)


@pytest.mark.parametrize("cls", [cp.EaseModel, cp.RP3BetaModel])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_single_matches_batch_for_unsorted_history(cls, dtype):
    model = cls(np.random.default_rng(5).standard_normal((45, 45)))
    x = csr_matrix((np.ones(4, dtype=dtype), [2, 0, 2, 1], [0, 4]), shape=(1, 45))
    for k in (0, 1, 10, 32, 33):
        single = model.recommend(x, k)
        batch = model.recommend_batch(x, k)[0]
        for actual, expected in zip(single, batch, strict=True):
            np.testing.assert_array_equal(actual, expected)
