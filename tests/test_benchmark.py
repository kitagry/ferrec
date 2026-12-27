import numpy as np

from benchmark import metrics, split


def test_split():
    events = np.array(
        [
            [1, 1, 5, 1],
            [1, 2, 5, 2],
            [2, 3, 4, 3],
            [1, 3, 4, 4],
            [1, 4, 4, 4],
            [2, 1, 1, 5],
            [3, 2, 4, 6],
        ]
    )
    train, truth, stats = split(events, 4)
    assert train.shape == (2, 3)
    assert truth == {0: {2}}
    assert stats["unseen_item"] == 1
    assert stats["unseen_user"] == 1
    np.testing.assert_allclose(metrics([0, 2], {1, 2}), [0.5, 1 / (np.log2(3) + 1)])


def test_compare():
    from benchmark import compare

    ref = {"ids": np.array([[1, 2]]), "scores": np.array([[3.0, 2.0]])}
    assert compare(ref, [[2, 1]], [[2.5, 3.0]]) == {
        "exact": 0,
        "overlap": 2,
        "max_score_error": 0.5,
    }
    assert compare(ref, [[3, 4]], [[2.0, 3.0]])["max_score_error"] is None
