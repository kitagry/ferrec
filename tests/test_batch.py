import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_order_and_short_rows(threads):
    model = cp.Model([[1], [-1], [0]], [[2], [2], [3], [0]])
    users = np.array([1, 0, 2, 0, 1])
    known = csr_matrix(
        [[1, 1, 1, 1], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0]],
        dtype=np.float32,
    )
    result = model.recommend_batch(users, known, 9, num_threads=threads)
    assert [ids.tolist() for ids, _ in result] == [
        [],
        [0, 1, 3],
        [0, 2, 3],
        [2, 0, 1, 3],
        [3],
    ]
    for i, (ids, scores) in enumerate(result):
        expected = model.recommend(users[i], known[i], 9)
        np.testing.assert_array_equal(ids, expected[0])
        np.testing.assert_array_equal(scores, expected[1])
        assert ids.dtype == np.int64 and scores.dtype == np.float64


def test_empty():
    model = cp.Model([[1]], [[1]])
    assert model.recommend_batch([], csr_matrix((0, 1))) == []
    assert model.recommend_batch([0], csr_matrix((1, 1)), 0)[0][0].size == 0


@pytest.mark.parametrize(
    "users,shape,k,threads",
    [
        ([0], (2, 1), 1, 1),
        ([], (0, 2), 1, 1),
        ([0], (1, 1), -1, 1),
        ([0], (1, 1), 1, 0),
        ([0], (1, 1), 1, -1),
        ([0], (1, 1), 1, 1.5),
        ([-1], (1, 1), 1, 1),
        ([1], (1, 1), 1, 1),
        ([0.1], (1, 1), 1, 1),
        ([[0]], (1, 1), 1, 1),
        ([True], (1, 1), 1, 1),
    ],
)
def test_invalid(users, shape, k, threads):
    with pytest.raises((ValueError, TypeError)):
        cp.Model([[1]], [[1]]).recommend_batch(
            users, csr_matrix(shape), k, num_threads=threads
        )


def test_csr_validation():
    model = cp.Model([[1]], [[1], [2]])
    known = csr_matrix(([2.0, -2.0, 0.0, 1.0], [1, 1, 0, 0], [0, 3, 4]), shape=(2, 2))
    result = model.recommend_batch([0, 0], known, num_threads=2)
    assert [ids.tolist() for ids, _ in result] == [[1, 0], [1]]
    assert known.nnz == 4
    with pytest.raises(TypeError):
        model.recommend_batch([0, 0], np.zeros((2, 2)))
    for field, value in [("data", np.inf), ("indices", -1), ("indptr", 5)]:
        bad = known.copy()
        getattr(bad, field)[1] = value
        with pytest.raises(ValueError):
            model.recommend_batch([0, 0], bad)


def test_parallel_error():
    with pytest.raises(ValueError):
        cp.Model([[1], [1e308]], [[2]]).recommend_batch(
            [0, 1], csr_matrix((2, 1)), num_threads=2
        )


@pytest.mark.parametrize("users,threads", [([True, 0], 1), ([1, 0], True)])
def test_bool_is_not_an_id_or_thread_count(users, threads):
    with pytest.raises((TypeError, ValueError)):
        cp.Model([[1], [2]], [[1]]).recommend_batch(
            users, csr_matrix((2, 1)), num_threads=threads
        )


def test_learned_batch():
    rng = np.random.default_rng(42)
    x = csr_matrix(rng.integers(-2, 3, size=(50, 201), dtype=np.int32))
    model = cp.fit(x, iterations=2)
    users = rng.integers(0, 50, size=37)
    for k in [1, 10, 33]:
        expected = [model.recommend(i, x[i], k) for i in users]
        for threads in [1, 2, 4, 8]:
            actual = model.recommend_batch(users, x[users], k, num_threads=threads)
            for (a, b), (c, d) in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, c)
                np.testing.assert_array_equal(b, d)


@pytest.mark.skipif(
    np.finfo(np.longdouble).tiny >= np.finfo(float).tiny, reason="no wider exponent"
)
def test_extended_precision():
    model = cp.Model([[1]], [[2], [1]])
    tiny = np.finfo(np.longdouble).tiny
    known = csr_matrix(
        (np.array([tiny, 1.0, -1.0], dtype=np.longdouble), [0, 1, 1], [0, 1, 3]),
        shape=(2, 2),
    )
    result = model.recommend_batch([0, 0], known, num_threads=2)
    assert [ids.tolist() for ids, _ in result] == [
        model.recommend(0, known[i])[0].tolist() for i in range(2)
    ]


def test_mixed_integer_users():
    model = cp.Model([[1], [-1]], [[1], [2]])
    result = model.recommend_batch([np.int64(0), np.uint64(1)], csr_matrix((2, 2)))
    assert [ids.tolist() for ids, _ in result] == [[1, 0], [0, 1]]


def test_batch_indices_avoid_python_int_copies():
    x = csr_matrix(np.eye(8, dtype=np.float64))
    ptr, ids = cp._batch_indices(x)
    assert isinstance(ptr, np.ndarray) and isinstance(ids, np.ndarray)
    np.testing.assert_array_equal(ptr, x.indptr)
    np.testing.assert_array_equal(ids, x.indices)


def test_double_precision_known_row():
    model = cp.Model([[1]], [[3], [2], [1]])
    data = np.array([1e-200, 0.0])
    indices = np.array([0, 1], dtype=np.int32)
    ids, _ = model._model.top_csr(0, indices, data, 2)
    assert ids == [1, 2]
    x = csr_matrix((data, indices, [0, 2]), shape=(1, 3))
    np.testing.assert_array_equal(model.recommend(0, x, 2)[0], ids)
    x.data[1] = np.nan
    with pytest.raises(ValueError):
        model.recommend(0, x)


def test_batch_swapped_indices():
    model = cp.Model([[1.0]], [[2.0], [3.0]])
    users = [0] * 8
    ptr = np.arange(9, dtype=np.int32)
    ids = np.arange(8, dtype=np.int32) % 2
    expected = model._model.batch(users, ptr, ids, 1, None)
    swapped = ptr.dtype.newbyteorder("S")
    actual = model._model.batch(
        users, ptr.astype(swapped), ids.astype(swapped), 1, None
    )
    assert actual == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_top_csr_rejects_swapped_values(dtype):
    model = cp.Model([[1]], [[3], [2]])
    indices = np.array([0], dtype=np.int32)
    data = np.array([-0.0], dtype=np.dtype(dtype).newbyteorder("S"))
    with pytest.raises(TypeError):
        model._model.top_csr(0, indices, data, 1)
