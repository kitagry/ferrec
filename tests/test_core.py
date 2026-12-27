import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


def test_item_models_share_history_semantics():
    x = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0]])
    histories = csr_matrix([[1, 0, 0, 0], [0, 0, 0, 0]])
    for m in [cp.fit_ease(x, regularization=1), cp.fit_rp3beta(x, beta=1)]:
        pairs = m.recommend_batch(histories)
        for row, (ids, scores) in zip(histories, pairs, strict=True):
            a, b = m.recommend(row)
            np.testing.assert_array_equal(ids, a)
            np.testing.assert_array_equal(scores, b)
        np.testing.assert_array_equal(pairs[1][0], np.arange(4))


def test_invalid_sample_pair():
    with pytest.raises(ValueError):
        cp._native.train_bpr(
            [0, 1],
            [0],
            [[1.0, 1.0]],
            [[1.0, 0.0]],
            [np.array([0], dtype=np.int64)],
            (0.1, 0.01, True),
        )


def test_scaled_confidence_underflow():
    tiny = csr_matrix([[1e-200]])
    model = cp.fit(tiny, factors=2, iterations=1, alpha=1e-200)
    np.testing.assert_array_equal(model.user_factors, [[0.0, 0.0]])
    np.testing.assert_array_equal(model.item_factors, [[0.0, 0.0]])
