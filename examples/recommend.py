import ferrec as cp
import numpy as np
from scipy.sparse import csr_matrix


def show(name, first, batch):
    ids, scores = first
    assert len(batch) == 2
    np.testing.assert_array_equal(ids, batch[0][0])
    np.testing.assert_array_equal(scores, batch[0][1])
    for (items, values), unseen in zip(batch, [{2, 3}, {1, 3}], strict=True):
        assert len(items) == len(values) == 2
        assert set(items) == unseen
        assert np.isfinite(values).all()
        assert values[0] >= values[1]
    print(name, ids, scores)


x = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0]])
als = cp.fit(x, seed=42)
bpr = cp.fit_bpr(
    x, factors=64, iterations=10, learning_rate=0.01, regularization=0.01, seed=42
)
for name, model in [("ALS", als), ("BPR", bpr)]:
    show(name, model.recommend(0, x[0], k=2), model.recommend_batch([0, 1], x, k=2))

ease = cp.fit_ease(x, regularization=1)
rp3 = cp.fit_rp3beta(x, beta=0.5)
for name, model in [("EASE", ease), ("RP3beta", rp3)]:
    show(name, model.recommend(x[0], k=2), model.recommend_batch(x, k=2))
