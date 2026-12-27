import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix

PARAMS = {
    "factors": 2,
    "iterations": 4,
    "learning_rate": 0.1,
    "regularization": 0.03,
    "seed": 7,
}
X = csr_matrix([[0, 2, 1, 0], [1, 0, 3, 0], [0, 0, 0, 0]])


@pytest.mark.parametrize("verify", [True, False])
def test_bpr_updates(verify):
    rng = np.random.default_rng(7)
    users = (rng.random((3, 3)) - 0.5) / 2
    items = (rng.random((4, 3)) - 0.5) / 2
    users[2] = items[3] = 0
    users[:, -1] = 1
    events = [(0, 1), (0, 2), (1, 0), (1, 2)]
    for p, q in rng.integers(4, size=(16, 2)):
        u, i = events[p]
        j = events[q][1]
        if i == j or (verify and (u, j) in events):
            continue
        diff = items[i] - items[j]
        grad = 1 / (1 + np.exp(users[u] @ diff))
        old = users[u].copy()
        users[u, :-1] += 0.1 * (grad * diff[:-1] - 0.03 * old[:-1])
        items[i] += 0.1 * (grad * old - 0.03 * items[i])
        items[j] += 0.1 * (-grad * old - 0.03 * items[j])
    model = cp.fit_bpr(X, **PARAMS, verify_negative_samples=verify)
    np.testing.assert_allclose(model.user_factors, users, atol=1e-14)
    np.testing.assert_allclose(model.item_factors, items, atol=1e-14)


def test_bpr_roundtrip(tmp_path):
    model = cp.fit_bpr(X, **PARAMS)
    other = cp.fit_bpr(X.astype(bool), **PARAMS)
    path = tmp_path / "bpr"
    model.save(path)
    for m in (other, cp.Model.load(path)):
        np.testing.assert_array_equal(m.user_factors, model.user_factors)
        np.testing.assert_array_equal(m.item_factors, model.item_factors)
        scores = model.item_factors @ model.user_factors[0]
        ids, actual = m.recommend(0, X[0])
        assert set(ids) == {0, 3}
        np.testing.assert_allclose(actual, sorted(scores[[0, 3]], reverse=True))


@pytest.mark.parametrize(
    "key,value",
    [
        ("factors", 0),
        ("iterations", -1),
        ("seed", -1),
        ("seed", None),
        ("learning_rate", np.inf),
        ("regularization", -0.1),
        ("learning_rate", 0),
        ("regularization", np.nan),
        ("verify_negative_samples", 1),
        ("iterations", True),
    ],
)
def test_invalid_option(key, value):
    with pytest.raises((ValueError, TypeError)):
        cp.fit_bpr(X, **(PARAMS | {key: value}))


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_event(value):
    x = X.astype(float)
    x.data[0] = value
    with pytest.raises(ValueError):
        cp.fit_bpr(x, **PARAMS)


def test_invalid_structure():
    with pytest.raises(TypeError):
        cp.fit_bpr(X.tocsc(), **PARAMS)
    x = X.copy()
    x.indices[0] = 4
    for bad in (x, csr_matrix((3, 4))):
        with pytest.raises(ValueError):
            cp.fit_bpr(bad, **PARAMS)


def test_all_known():
    full = csr_matrix(np.ones((2, 3)))
    one = cp.fit_bpr(full, **(PARAMS | {"iterations": 1}))
    many = cp.fit_bpr(full, **PARAMS)
    np.testing.assert_array_equal(one.user_factors, many.user_factors)
    np.testing.assert_array_equal(one.item_factors, many.item_factors)


def test_unsorted_duplicates():
    x = csr_matrix(([1, 1, 1, 1, 1], [2, 1, 2, 2, 0], [0, 3, 5, 5]), shape=X.shape)
    model = cp.fit_bpr(x, **PARAMS)
    expected = cp.fit_bpr(X, **PARAMS)
    np.testing.assert_array_equal(model.user_factors, expected.user_factors)
    np.testing.assert_array_equal(model.item_factors, expected.item_factors)
    np.testing.assert_array_equal(x.indices, [2, 1, 2, 2, 0])


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("nitems", [65, 10000])
def test_bpr_64_exact_updates(nitems, verify):
    from math import exp

    events = [(0, 0), (0, 63), (0, 64), (1, 1), (1, 64), (2, 63), (2, nitems - 1)]
    x = csr_matrix((np.ones(len(events)), tuple(zip(*events))), shape=(3, nitems))
    rng = np.random.default_rng(7)
    users = (rng.random((3, 65)) - 0.5) / 64
    items = (rng.random((nitems, 65)) - 0.5) / 64
    users[:, -1] = 1
    items[np.bincount(x.indices, minlength=nitems) == 0] = 0
    for p, q in rng.integers(len(events), size=(4 * len(events), 2)):
        u, i = events[p]
        j = events[q][1]
        if i == j or (verify and (u, j) in events):
            continue
        old = users[u].copy()
        diff = items[i] - items[j]
        grad = 1 / (1 + exp(sum(old * diff)))
        users[u, :-1] += 0.1 * (grad * diff[:-1] - 0.03 * old[:-1])
        items[i] += 0.1 * (grad * old - 0.03 * items[i])
        items[j] += 0.1 * (-grad * old - 0.03 * items[j])
    model = cp.fit_bpr(x, **(PARAMS | {"factors": 64}), verify_negative_samples=verify)
    np.testing.assert_array_equal(model.user_factors, users)
    np.testing.assert_array_equal(model.item_factors, items)
