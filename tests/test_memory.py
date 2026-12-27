import tracemalloc

import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


@pytest.mark.parametrize("cg", [False, True])
def test_initialization_allocations(cg):
    shape = (1024, 1024)
    x = csr_matrix(shape)
    width = 64
    cp.fit(csr_matrix((1, 1)), iterations=1, use_cg=cg)
    if tracemalloc.is_tracing():
        pytest.skip("requires an isolated allocation trace")
    tracemalloc.start()
    try:
        cp.fit(x, factors=width, iterations=1, use_cg=cg)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * sum(shape) * width * np.dtype(np.float64).itemsize


@pytest.mark.parametrize("cg", [False, True])
@pytest.mark.parametrize("threads", [1, 4])
def test_rectangular_training(cg, threads):
    rng = np.random.default_rng(311)
    raw = rng.integers(-2, 4, size=(19, 35))
    raw[5:7] = 0
    raw[:, 8:11] = 0
    x = csr_matrix(raw)
    x.indices = x.indices.astype(np.int64)
    x.indptr = x.indptr.astype(np.int64)
    expected = cp.fit(csr_matrix(raw), use_cg=cg, iterations=3, factors=7)
    actual = cp.fit(x, use_cg=cg, num_threads=threads, iterations=3, factors=7)
    np.testing.assert_array_equal(actual.user_factors, expected.user_factors)
    np.testing.assert_array_equal(actual.item_factors, expected.item_factors)
    np.testing.assert_array_equal(x.toarray(), raw)
    assert actual.recommend(3, x[3])[0].size == min(10, x.shape[1] - x[3].nnz)


@pytest.mark.parametrize("values", [[[1.0, -2.0]], [[1.0, -2.0], [0.0, 1.0]]])
def test_scaling_keeps_input_read_only(values):
    x = csr_matrix(values)
    x.data.flags.writeable = False
    cp.fit(x, alpha=10)
    np.testing.assert_array_equal(x.toarray(), values)


def test_bpr_sampling_memory():
    x = csr_matrix(np.ones((512, 1024), dtype=bool))
    if tracemalloc.is_tracing():
        pytest.skip("requires an isolated allocation trace")
    tracemalloc.start()
    try:
        cp.fit_bpr(
            x, factors=2, iterations=2, learning_rate=0.01, regularization=0, seed=0
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < x.nnz * 2 * np.dtype(np.int64).itemsize
