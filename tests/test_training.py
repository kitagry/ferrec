import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


def dense_update(values, fixed, previous, steps):
    result = np.zeros_like(previous)
    for i, row in enumerate(values):
        if not row.any():
            continue
        c = np.diag(np.where(row == 0, 1.0, 2 * abs(row)))
        a = fixed.T @ c @ fixed + 0.25 * np.eye(fixed.shape[1])
        b = fixed.T @ c @ (row > 0)
        x = previous[i].copy()
        residual = b - a @ x
        direction = residual.copy()
        tolerance = (residual @ residual) * 1e-24
        for _ in range(steps):
            norm = residual @ residual
            if norm <= tolerance:
                break
            x += norm / (direction @ a @ direction) * direction
            residual = b - a @ x
            direction = residual + (residual @ residual / norm) * direction
        result[i] = x
    return result


@pytest.mark.parametrize("steps", [1, 2, 3])
@pytest.mark.parametrize("width", [3, 64, 128])
def test_cg(steps, width):
    values = np.array([[2.0, -3, 0, 0], [0.25, 1, 4, 0], [0, 0, 0, 0], [-2, 0, 0, 0]])
    rng = np.random.default_rng(42)
    users = rng.random((4, width)) * 0.01
    items = rng.random((4, width)) * 0.01
    for _ in range(2):
        users = dense_update(values, items, users, steps)
        items = dense_update(values.T, users, items, steps)
    model = cp.fit(
        csr_matrix(values),
        factors=width,
        regularization=0.25,
        alpha=2,
        iterations=2,
        seed=42,
        use_cg=True,
        cg_steps=steps,
    )
    np.testing.assert_allclose(model.user_factors, users, atol=1e-9)
    np.testing.assert_allclose(model.item_factors, items, atol=1e-9)
    np.testing.assert_array_equal(model.user_factors[2], 0.0)
    np.testing.assert_array_equal(model.item_factors[3], 0.0)


@pytest.mark.parametrize("cg", [True, False])
def test_parallel_training(cg):
    rng = np.random.default_rng(2)
    x = csr_matrix(rng.integers(-2, 5, size=(57, 42)))
    expected = cp.fit(x, seed=1, **({"use_cg": True} if cg else {}))
    for threads in [1, 2, 8, 2]:
        actual = cp.fit(x, use_cg=cg, seed=1, num_threads=threads)
        np.testing.assert_array_equal(actual.user_factors, expected.user_factors)
        np.testing.assert_array_equal(actual.item_factors, expected.item_factors)
    empty = cp.fit(csr_matrix((2, 4)), use_cg=cg, num_threads=2)
    np.testing.assert_array_equal(empty.user_factors, 0)
    np.testing.assert_array_equal(empty.item_factors, 0)


@pytest.mark.parametrize(
    "params",
    [
        {"num_threads": 0},
        {"num_threads": -1},
        {"num_threads": True},
        {"num_threads": 1.5},
        {"cg_steps": 0},
        {"cg_steps": -1},
        {"cg_steps": True},
        {"cg_steps": 0.5},
        {"use_cg": "false"},
        {"use_cg": 1},
    ],
)
def test_training_options(params):
    with pytest.raises((ValueError, TypeError)):
        cp.fit(csr_matrix([[1.0]]), **params)


def test_cg_invalid_data():
    for value in [np.inf, np.nan, 1e308]:
        with pytest.raises(ValueError):
            cp.fit(csr_matrix([[value]]), use_cg=True, num_threads=2)


def test_cg_converges_to_direct():
    matrix = csr_matrix([[1.0, 0.0, -2.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    direct = cp.fit(matrix, factors=3, iterations=2, seed=21)
    cg = cp.fit(
        matrix,
        factors=3,
        iterations=2,
        seed=21,
        use_cg=True,
        cg_steps=12,
        num_threads=2,
    )
    np.testing.assert_allclose(cg.user_factors, direct.user_factors, atol=1e-8)
    np.testing.assert_allclose(cg.item_factors, direct.item_factors, atol=1e-8)


def test_small_scale_cg():
    x = csr_matrix([[1.0]])
    params = {
        "factors": 1,
        "iterations": 1,
        "alpha": 1e-9,
        "regularization": 1e-12,
        "seed": 0,
    }
    direct = cp.fit(x, **params)
    cg = cp.fit(x, use_cg=True, cg_steps=1, **params)
    item = np.random.default_rng(0).random(2)[1] * 0.01
    user = item / (item**2 + 1e-3)
    for model in (cg, direct):
        np.testing.assert_allclose(model.user_factors, user, rtol=1e-6)
        np.testing.assert_allclose(
            model.item_factors, user / (user**2 + 1e-3), rtol=1e-6
        )


@pytest.mark.parametrize("field", ["indices", "indptr", "data"])
def test_swapped_csr_buffers(field):
    x = csr_matrix([[0.0, 2.0]])
    expected = cp.fit(x, iterations=1, factors=1)
    values = getattr(x, field)
    setattr(x, field, values.astype(values.dtype.newbyteorder("S")))
    actual = cp.fit(x, iterations=1, factors=1)
    np.testing.assert_array_equal(actual.user_factors, expected.user_factors)
    np.testing.assert_array_equal(actual.item_factors, expected.item_factors)


@pytest.mark.parametrize("field", ["indices", "indptr", "data"])
def test_native_train_swapped_sequences(field):
    args = {
        "indptr": np.array([0, 1], dtype=np.int32),
        "indices": np.array([1], dtype=np.int32),
        "data": np.array([2.0]),
    }
    expected = cp._native.train(*args.values(), [[1.0], [2.0]], 0.1, 1)
    a = args[field]
    args[field] = a.astype(a.dtype.newbyteorder("S"))
    actual = cp._native.train(*args.values(), [[1.0], [2.0]], 0.1, 1)
    np.testing.assert_array_equal(actual.users, expected.users)
    np.testing.assert_array_equal(actual.items, expected.items)
