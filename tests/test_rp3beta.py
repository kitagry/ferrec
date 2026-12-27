import hashlib
import os
import struct

import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix

X = csr_matrix(
    [
        [2, 1, 0, 0, 0],
        [1, 0, 3, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ]
)
BASE = np.array(
    [
        [1 / 2, 1 / 4, 1 / 4, 0, 0],
        [1 / 6, 2 / 3, 0, 1 / 6, 0],
        [1 / 2, 0, 1 / 2, 0, 0],
        [0, 1 / 2, 0, 1 / 2, 0],
        [0, 0, 0, 0, 0],
    ]
)


@pytest.mark.parametrize("beta", [0, 0.1, 0.25, 0.5, 0.75, 1])
def test_graph(beta):
    m = cp.fit_rp3beta(X, beta=beta)
    assert isinstance(m, cp.RP3BetaModel)
    assert m.weights.dtype == np.float64
    expected = BASE * [2 ** (-beta), 3 ** (-beta), 1, 1, 0]
    np.testing.assert_allclose(m.weights, expected, atol=1e-15)
    np.testing.assert_array_equal(m.weights[4], 0)
    np.testing.assert_array_equal(m.weights[:, 4], 0)
    np.testing.assert_array_equal(
        m.weights, cp.fit_rp3beta(X.astype(bool), beta=beta).weights
    )


def test_popularity_and_history():
    plain = cp.fit_rp3beta(X, beta=0)
    m = cp.fit_rp3beta(X, beta=1)
    h = csr_matrix(
        [
            [1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ]
    )
    np.testing.assert_array_equal(plain.recommend(h[0], 1)[0], [1])
    batch = m.recommend_batch(h)
    assert len(batch) == 5
    for row, (ids, scores) in zip(h, batch, strict=True):
        a, b = m.recommend(row)
        np.testing.assert_array_equal(a, ids)
        np.testing.assert_array_equal(b, scores)
    np.testing.assert_array_equal(batch[0][0], [2, 1, 3, 4])
    np.testing.assert_allclose(batch[0][1], [1 / 4, 1 / 12, 0, 0])
    np.testing.assert_array_equal(batch[1][0], [1, 2, 4])
    np.testing.assert_allclose(batch[1][1], [1 / 4, 1 / 4, 0])
    np.testing.assert_array_equal(batch[2][0], [0, 1, 2, 3])
    np.testing.assert_array_equal(batch[3][0], np.arange(5))
    assert batch[4][0].size == 0


@pytest.mark.parametrize("beta", [-1, np.nan, np.inf, True, "1", 1j, None])
def test_invalid_beta(beta):
    with pytest.raises((TypeError, ValueError)):
        cp.fit_rp3beta(X, beta=beta)


def test_binary_input():
    x = csr_matrix(([1, 1, 1], [1, 0, 1], [0, 3]), shape=(1, 2))
    m = cp.fit_rp3beta(x, beta=0)
    np.testing.assert_array_equal(m.weights, 0.5)
    np.testing.assert_array_equal(x.indices, [1, 0, 1])
    for bad in (
        X.tocsc(),
        csr_matrix([[0, -1]]),
        csr_matrix([[np.inf]]),
        csr_matrix((0, 2)),
    ):
        with pytest.raises((TypeError, ValueError)):
            cp.fit_rp3beta(bad, beta=0)


def test_save_load(tmp_path):
    model = cp.fit_rp3beta(X, beta=0.25)
    path = tmp_path / "rp3"
    model.save(path)
    raw = path.read_bytes()
    with pytest.raises(FileExistsError):
        model.save(path)
    assert path.read_bytes() == raw
    restored = cp.RP3BetaModel.load(path)
    np.testing.assert_array_equal(restored.weights, model.weights)
    for a, b in zip(model.recommend_batch(X), restored.recommend_batch(X), strict=True):
        np.testing.assert_array_equal(a, b)
    other = tmp_path / "als"
    cp.Model([[1]], [[1]]).save(other)
    with pytest.raises(ValueError):
        cp.Model.load(path)
    with pytest.raises(ValueError):
        cp.RP3BetaModel.load(other)
    with pytest.raises(ValueError):
        cp.RP3BetaModel.load(os.devnull)
    for i, data in enumerate(
        [b"", raw[:-1], raw + b"x", raw[:-1] + bytes([raw[-1] ^ 1])]
    ):
        bad = tmp_path / str(i)
        bad.write_bytes(data)
        with pytest.raises(ValueError):
            cp.RP3BetaModel.load(bad)


@pytest.mark.parametrize(
    "dims,value", [((1, 0, 1), np.nan), ((2**63, 0, 2**63), 0.0), ((1, 1, 1), 0.0)]
)
def test_invalid_header(tmp_path, dims, value):
    path = tmp_path / "bad"
    body = struct.pack("<8sIQQQd", b"CPRRP3BT", 1, *dims, value)
    path.write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(ValueError):
        cp.RP3BetaModel.load(path)


def test_only_isolated_vertices():
    model = cp.fit_rp3beta(csr_matrix((2, 3)), beta=0.5)
    np.testing.assert_array_equal(model.weights, np.zeros((3, 3)))
    np.testing.assert_array_equal(
        model.recommend(csr_matrix([[0, 1, 0]])), [[0, 2], [0, 0]]
    )


def test_invalid_replaced_weights(tmp_path):
    m = cp.fit_rp3beta(X, beta=0)
    m.weights = np.ones((3, 2))
    with pytest.raises(ValueError):
        m.save(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
