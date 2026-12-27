import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


def test_ranking():
    model = cp.Model([[2, -1]], [[1, 1], [3, 1], [1, 1], [0, 2]])
    known = csr_matrix([[0, -2, 0, 0]])
    ids, scores = model.recommend(0, known, 8)
    np.testing.assert_array_equal(ids, [0, 2, 3])
    np.testing.assert_array_equal(scores, [1, 1, -2])
    assert model.recommend(0, known, 1)[0].tolist() == [0]
    assert model.recommend(0, csr_matrix([[1] * 4]), 2)[0].size == 0
    for user, row, k in [
        (-1, known, 1),
        (1, known, 1),
        (0, known, -1),
        (0, csr_matrix((1, 2)), 1),
    ]:
        with pytest.raises(ValueError):
            model.recommend(user, row, k)


def test_invalid_factors():
    for items in [[[1]], [[np.inf, 2]], [], [[1 + 1j, 2]]]:
        with pytest.raises(ValueError):
            cp.Model([[1, 2]], items)


def test_als():
    ratings = np.array([[2, -3, 0, 0], [0, 1, 4, 0], [0, 0, 0, 0]])

    def solve(r, y):
        result = []
        for row in r:
            c = np.diag(np.where(row == 0, 1, 2 * abs(row)))
            result.append(
                np.linalg.solve(y.T @ c @ y + 0.25 * np.eye(2), y.T @ c @ (row > 0))
            )
        return np.array(result)

    rng = np.random.default_rng(42)
    rng.random((3, 2))
    users = solve(ratings, rng.random((4, 2)) * 0.01)
    items = solve(ratings.T, users)

    def fit():
        return cp.fit(
            csr_matrix(ratings),
            factors=2,
            regularization=0.25,
            alpha=2,
            iterations=1,
            seed=42,
        )

    model = fit()
    np.testing.assert_allclose(model.user_factors, users)
    np.testing.assert_allclose(model.item_factors, items)
    np.testing.assert_array_equal(model.item_factors, fit().item_factors)
    np.testing.assert_array_equal(cp.fit(csr_matrix((2, 3))).user_factors, 0)


@pytest.mark.parametrize(
    "params",
    [{"alpha": 0}, {"regularization": np.nan}, {"iterations": 0}, {"factors": -1}],
)
def test_params(params):
    with pytest.raises(ValueError):
        cp.fit(csr_matrix([[1]]), **params)


def test_csr():
    with pytest.raises(TypeError):
        cp.fit(np.eye(2))
    for bad in [csr_matrix([[np.nan]]), csr_matrix((0, 3))]:
        with pytest.raises(ValueError):
            cp.fit(bad)


def test_invalid_indices():
    row = csr_matrix([[1, 0]])
    row.indices = np.array([0.5])
    with pytest.raises(ValueError):
        cp.fit(row)


def test_duplicates_and_zeros():
    row = csr_matrix(([1, -1, 0, 1], [0, 0, 1, 2], [0, 4]), shape=(1, 3))
    ids, _ = cp.Model([[1]], [[1], [2], [3]]).recommend(0, row)
    np.testing.assert_array_equal(ids, [1, 0])
    assert row.nnz == 4


def test_native_training_result():
    result = cp._native.train([0, 1], [0], [1.0], [[1.0]], 0.1, 1)
    assert isinstance(result, cp._native.Ranker)


def test_bad_pointers():
    bad = csr_matrix([[1], [0]], dtype=np.float32)
    bad.indptr[1] = 2
    with pytest.raises(ValueError):
        cp.fit(bad)
    known = csr_matrix([[1]])
    known.indptr[0] = 1
    with pytest.raises(ValueError):
        cp.Model([[1]], [[2]]).recommend(0, known)


@pytest.mark.parametrize(
    "n,width", [(1, 1), (15, 3), (16, 16), (17, 16), (129, 31), (201, 16)]
)
def test_exact_ranking(n, width):
    rng = np.random.default_rng(59)
    x = rng.normal(size=width)
    y = rng.normal(size=(n, width))
    y[::3] = y[0]
    model = cp.Model([x], y)
    np.testing.assert_array_equal(model.item_factors, y)
    row = csr_matrix((np.arange(n) % 5 == 2).astype(np.float32)[None, :])
    scores = [
        sum([float(a * b) for a, b in zip(x, r, strict=True)], start=np.float64(0))
        for r in y
    ]
    expected = sorted(set(range(n)) - set(row.indices), key=lambda i: (-scores[i], i))
    for k in [0, 1, 10, 32, 33, 64, n + 1]:
        ids, values = model.recommend(0, row, k)
        np.testing.assert_array_equal(ids, expected[:k])
        np.testing.assert_array_equal(values, [scores[i] for i in expected[:k]])


def test_buffer_ranking():
    model = cp.Model([[1]], [[2], [2], [3]])
    row = csr_matrix([[0, -1, 0]], dtype=np.float32)
    assert model._model.top_csr(0, row.indices, row.data, 2) == ([2, 0], [3.0, 2.0])
    for value in (np.inf, np.nan):
        row.data[0] = value
        with pytest.raises(ValueError):
            model.recommend(0, row)
    row.data[0] = 0
    assert model.recommend(0, row)[0].tolist() == [2, 0, 1]
    for invalid in (-1, 3):
        row.indices[0] = invalid
        with pytest.raises(ValueError):
            model.recommend(0, row)


def test_score_overflow():
    model = cp.Model([[1e308]], [[2], [1]])
    with pytest.raises(ValueError):
        model.recommend(0, csr_matrix((1, 2)))
    assert model.recommend(0, csr_matrix([[1, 0]], dtype=np.float32))[0].tolist() == [1]


def test_noncanonical_csr():
    model = cp.Model([[1]], [[1], [2], [3]])
    known = csr_matrix(
        (np.array([1, -1, 1], dtype=np.float32), [2, 2, 1], [0, 3]), shape=(1, 3)
    )
    for strided in [False, True]:
        if strided:
            known.data = np.repeat(known.data, 2)[::2]
            known.indices = np.repeat(known.indices, 2)[::2]
        assert model.recommend(0, known)[0].tolist() == [2, 0]
        assert known.nnz == 3
