from functools import lru_cache
from operator import index
from os import PathLike, getpid

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.sparse import csr_matrix

from . import _native, _storage

Factors = NDArray[np.float64]


def _matrix(values: ArrayLike) -> Factors:
    a = np.asarray(values)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real matrix")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a


def _check_structure(row: csr_matrix, *, allow_empty: bool = False) -> None:
    if not isinstance(row, csr_matrix) or row.dtype.kind not in "iufb":
        raise TypeError("expected a real CSR matrix")
    if not row.shape[1] or (not allow_empty and not row.shape[0]):
        raise ValueError("empty dimension")
    ptr, ids, data = row.indptr, row.indices, row.data
    if (
        ptr.dtype.kind != "i"
        or ids.dtype.kind != "i"
        or ptr.shape != (row.shape[0] + 1,)
        or ids.ndim != 1
        or data.shape != ids.shape
        or ptr[0] != 0
        or ptr[-1] != len(ids)
    ):
        raise ValueError("invalid CSR structure")


def _check_indices(row: csr_matrix) -> None:
    ptr, ids = row.indptr, row.indices
    if (ptr[1:] < ptr[:-1]).any() or (ids < 0).any() or (ids >= row.shape[1]).any():
        raise ValueError("invalid CSR structure")


def _normalize(row: csr_matrix) -> csr_matrix:
    _check_indices(row)
    ids, data = row.indices, row.data
    if (
        row.shape[0] == 1
        and (ids[1:] > ids[:-1]).all()
        and np.isfinite(data).all()
        and data.all()
    ):
        return row
    row = row.astype(np.float64, copy=True)
    row.sum_duplicates()
    row.eliminate_zeros()
    if not np.isfinite(row.data).all():
        raise ValueError("nonfinite interactions")
    return row


def _batch_indices(
    known: csr_matrix,
) -> tuple[list[int], list[int]] | tuple[NDArray[np.int32], NDArray[np.int32]]:
    if known.dtype.kind == "f" and known.dtype.itemsize > 8:
        _check_indices(known)
        ptr = [0]
        ids: list[int] = []
        for i in range(known.shape[0]):
            ids.extend(_normalize(known[i]).indices.tolist())
            ptr.append(len(ids))
        return ptr, ids
    rows = _normalize(known)
    if rows.indptr.dtype == rows.indices.dtype == np.int32:
        return rows.indptr, rows.indices
    return rows.indptr.tolist(), rows.indices.tolist()


def _user_ids(users: ArrayLike, n: int) -> list[int]:
    if isinstance(users, np.ndarray) and users.ndim == 1 and users.dtype.kind in "iu":
        if (users < 0).any() or (users >= n).any():
            raise ValueError("invalid user")
        return users.tolist()
    raw = np.asarray(users, dtype=object)
    if raw.ndim != 1 or any(isinstance(x, (bool, np.bool_)) for x in raw):
        raise ValueError("expected a vector of user IDs")
    ids = [index(x) for x in raw]
    if any(i < 0 or i >= n for i in ids):
        raise ValueError("invalid user")
    return ids


@lru_cache(maxsize=1)
def _pool(pid: int, threads: int) -> _native.Pool:
    return _native.Pool(threads)


class Model:
    def __init__(self, user_factors: ArrayLike, item_factors: ArrayLike):
        users, items = _matrix(user_factors), _matrix(item_factors)
        if users.shape[1] != items.shape[1]:
            raise ValueError("factor widths differ")
        self._model = _native.Ranker(users.tolist(), items.tolist())
        self._shape = (len(users), len(items))

    @property
    def user_factors(self) -> Factors:
        return np.asarray(self._model.users)

    @property
    def item_factors(self) -> Factors:
        return np.asarray(self._model.items)

    def save(self, path: str | PathLike[str]) -> None:
        """Save inference factors to a new file without overwriting an existing path."""
        _storage.save(path, self.user_factors, self.item_factors)

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "Model":
        """Restore inference factors. Supply known interactions separately at prediction time."""
        return cls(*_storage.load(path))

    def recommend(
        self, user: int, known: csr_matrix, k: int = 10
    ) -> tuple[NDArray[np.int64], Factors]:
        user, k = index(user), index(k)
        n, m = self._shape
        if not 0 <= user < n or k < 0:
            raise ValueError("invalid user or k")
        _check_structure(known)
        if known.shape != (1, m):
            raise ValueError("expected one row over all items")
        k = min(k, m)
        result = None
        if (
            known.indices.dtype == np.int32
            and known.dtype in (np.float32, np.float64)
            and known.indices.flags.aligned
            and known.data.flags.aligned
        ):
            result = self._model.top_csr(user, known.indices, known.data, k)
        if result is None:
            result = self._model.top(user, _normalize(known).indices.tolist(), k)
        ids, scores = result
        return np.asarray(ids, dtype=np.int64), np.asarray(scores, dtype=np.float64)

    def recommend_batch(
        self, users: ArrayLike, known: csr_matrix, k: int = 10, *, num_threads: int = 1
    ) -> list[tuple[NDArray[np.int64], Factors]]:
        """Return one (ids, scores) pair per input row, using at most num_threads workers."""
        if isinstance(num_threads, (bool, np.bool_)) or isinstance(k, (bool, np.bool_)):
            raise TypeError("expected integer k and num_threads")
        k, threads = index(k), index(num_threads)
        n, m = self._shape
        if k < 0 or threads < 1:
            raise ValueError("invalid k or thread count")
        u = _user_ids(users, n)
        _check_structure(known, allow_empty=True)
        if known.shape != (len(u), m):
            raise ValueError("expected one row per user over all items")
        if not len(u):
            return []
        if len(u) == 1:
            return [self.recommend(int(u[0]), known, k)]
        ptr, ids = _batch_indices(known)
        pool = _pool(getpid(), min(threads, len(u))) if threads > 1 else None
        batch = self._model.batch(u, ptr, ids, min(k, m), pool)
        return [
            (np.asarray(ids, dtype=np.int64), np.asarray(scores, dtype=np.float64))
            for ids, scores in batch
        ]


def fit(
    interactions: csr_matrix,
    *,
    factors: int = 16,
    iterations: int = 5,
    alpha: float = 1.0,
    regularization: float = 0.1,
    seed: int = 0,
    use_cg: bool = False,
    cg_steps: int = 3,
    num_threads: int = 1,
) -> Model:
    """Nonzeros have confidence alpha * abs(value), preference value > 0. Missing entries have confidence 1 and preference 0."""
    if not isinstance(use_cg, (bool, np.bool_)) or any(
        isinstance(v, (bool, np.bool_)) for v in (cg_steps, num_threads)
    ):
        raise TypeError("expected a boolean solver flag and integer counts")
    cg_steps, num_threads = index(cg_steps), index(num_threads)
    factors, iterations = index(factors), index(iterations)
    if min(factors, iterations, cg_steps, num_threads) < 1 or not all(
        np.isfinite(x) and x > 0 for x in (alpha, regularization)
    ):
        raise ValueError("expected finite positive parameters")
    _check_structure(interactions)
    matrix = _normalize(interactions)
    n, m = matrix.shape
    rng = np.random.default_rng(seed)
    users = rng.random((n, factors))
    if use_cg:
        users *= 0.01
    cg = (users, cg_steps) if use_cg else None
    del users
    initial = rng.random((m, factors))
    initial *= 0.01
    confidence = matrix.data.astype(np.float64, copy=matrix is interactions)
    confidence *= alpha
    ranker = _native.train(
        matrix.indptr,
        matrix.indices,
        confidence,
        initial,
        regularization,
        iterations,
        pool=_pool(getpid(), min(num_threads, max(n, m))) if num_threads > 1 else None,
        cg=cg,
    )
    model = Model.__new__(Model)
    model._model = ranker
    model._shape = (n, m)
    return model


def fit_bpr(
    user_items: csr_matrix,
    *,
    factors: int,
    iterations: int,
    learning_rate: float,
    regularization: float,
    seed: int,
    verify_negative_samples: bool = True,
) -> Model:
    """Sample positive CSR entries by frequency and reserve the last factor for bias."""
    if not isinstance(verify_negative_samples, (bool, np.bool_)) or any(
        isinstance(v, (bool, np.bool_))
        for v in (factors, iterations, seed, learning_rate, regularization)
    ):
        raise TypeError("invalid BPR parameter type")
    factors, iterations, seed = index(factors), index(iterations), index(seed)
    if min(factors, iterations) < 1 or seed < 0:
        raise ValueError("invalid BPR counts or seed")
    for v in (learning_rate, regularization):
        if not np.isscalar(v) or np.asarray(v).dtype.kind not in "iuf":
            raise TypeError("expected a real scalar")
    learning_rate, regularization = float(learning_rate), float(regularization)
    if not (0 < learning_rate < np.inf and 0 <= regularization < np.inf):
        raise ValueError("invalid BPR learning rate or regularization")
    _check_structure(user_items)
    _check_indices(user_items)
    if not user_items.nnz or not np.all(
        np.isfinite(user_items.data) & (user_items.data > 0)
    ):
        raise ValueError("expected positive finite interactions")
    matrix = user_items.copy()
    matrix.data = np.ones(matrix.nnz, dtype=bool)
    matrix.sum_duplicates()
    n, m = matrix.shape
    rng = np.random.default_rng(seed)
    users = (rng.random((n, factors + 1)) - 0.5) / factors
    items = (rng.random((m, factors + 1)) - 0.5) / factors
    users[np.diff(matrix.indptr) == 0] = 0
    users[:, -1] = 1
    unseen = np.ones(m, dtype=bool)
    unseen[matrix.indices] = False
    items[unseen] = 0
    batch_size = 32768
    samples = (
        rng.integers(matrix.nnz, size=(min(batch_size, matrix.nnz - start), 2))
        for _ in range(iterations)
        for start in range(0, matrix.nnz, batch_size)
    )
    model = Model.__new__(Model)
    model._model = _native.train_bpr(
        matrix.indptr,
        matrix.indices,
        users,
        items,
        samples,
        (learning_rate, regularization, bool(verify_negative_samples)),
    )
    model._shape = matrix.shape
    return model


def _check_positive(x: csr_matrix) -> None:
    if not np.all(np.isfinite(x.data) & (x.data > 0)):
        raise ValueError("expected positive finite interactions")


def _binary_csr(x: csr_matrix, *, training: bool) -> csr_matrix:
    _check_structure(x, allow_empty=not training)
    _check_indices(x)
    _check_positive(x)
    if training and not x.nnz:
        raise ValueError("expected positive finite interactions")
    matrix = x.copy()
    matrix.data = np.ones(matrix.nnz, dtype=np.float64)
    matrix.sum_duplicates()
    matrix.data.fill(1)
    return matrix


def _ease_top(
    scores: Factors, known: NDArray, k: int
) -> tuple[NDArray[np.int64], Factors]:
    count = min(k, scores.size - known.size)
    if count == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite EASE scores")
    scores[known] = -np.inf
    threshold = np.partition(scores, -count)[-count]
    higher = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)[: count - len(higher)]
    ids = np.concatenate((higher[np.argsort(-scores[higher], kind="stable")], ties))
    return ids.astype(np.int64, copy=False), scores[ids]


class _ItemModel:
    def __init__(self, weights: ArrayLike):
        matrix = _matrix(weights)
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("expected square item weights")
        self.weights = matrix

    def recommend(
        self, history: csr_matrix, k: int = 10
    ) -> tuple[NDArray[np.int64], Factors]:
        _check_structure(history)
        if history.shape[0] != 1:
            raise ValueError("expected one history row")
        if (
            type(k) is int
            and 0 <= k <= 32
            and type(self) in (EaseModel, RP3BetaModel)
            and history.shape[1] == len(self.weights)
            and history.indptr.dtype == np.int32
            and history.indices.dtype == np.int32
            and self.weights.dtype == np.float64
            and self.weights.flags.c_contiguous
            and history.indptr.flags.aligned
            and history.indices.flags.aligned
            and self.weights.flags.aligned
            and history.data.dtype in (np.float32, np.float64)
            and history.data.flags.c_contiguous
            and history.data.flags.aligned
        ):
            ids, scores = _native.ease_one(
                history.indices, history.data, self.weights, k
            )
            return np.asarray(ids, dtype=np.int64), np.asarray(scores, dtype=np.float64)
        return self.recommend_batch(history, k)[0]

    def recommend_batch(
        self, histories: csr_matrix, k: int = 10
    ) -> list[tuple[NDArray[np.int64], Factors]]:
        if isinstance(k, (bool, np.bool_)):
            raise TypeError("expected integer k")
        k = index(k)
        _check_structure(histories, allow_empty=True)
        if histories.shape[1] != len(self.weights) or k < 0:
            raise ValueError("invalid item count or k")
        if (
            k <= 32
            and histories.indptr.dtype == np.int32
            and histories.indices.dtype == np.int32
            and self.weights.dtype == np.float64
            and self.weights.flags.c_contiguous
            and all(
                a.flags.aligned
                for a in (
                    histories.indices,
                    histories.indptr,
                    self.weights,
                )
            )
        ):
            _check_positive(histories)
            batch = _native.ease_batch(
                histories.indptr, histories.indices, self.weights, k
            )
            return [
                (np.asarray(ids, dtype=np.int64), np.asarray(values, dtype=np.float64))
                for ids, values in batch
            ]
        rows = _binary_csr(histories, training=False)
        result = []
        for start in range(0, rows.shape[0], 128):
            block = rows[start : start + 128] @ self.weights
            for i, scores in enumerate(block, start):
                known = rows.indices[rows.indptr[i] : rows.indptr[i + 1]]
                result.append(_ease_top(scores, known, k))
        return result


class EaseModel(_ItemModel):
    pass


def fit_ease(interactions: csr_matrix, *, regularization: float) -> EaseModel:
    """Fit binary interactions with input items in rows and targets in columns."""
    if (
        not np.isscalar(regularization)
        or np.asarray(regularization).dtype.kind not in "iuf"
    ):
        raise TypeError("expected real regularization")
    reg = float(regularization)
    if not 0 < reg < np.inf:
        raise ValueError("expected finite positive regularization")
    x = _binary_csr(interactions, training=True)
    if x.indices.dtype == np.int32 and x.indptr.dtype == np.int32:
        gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64, order="F")
        _native.ease_gram(x.indptr, x.indices, gram.T)
    else:
        gram = (x.T @ x).toarray(order="F")
    np.fill_diagonal(gram, gram.diagonal() + reg)
    factor, info = dpotrf(gram, clean=False, overwrite_a=True)
    if info:
        raise ValueError("EASE system is not positive definite")
    inverse, info = dpotri(factor, overwrite_c=True)
    if info:
        raise ValueError("singular EASE system")
    weights = inverse.T
    _native.normalize_inverse(weights)
    return EaseModel(weights)


class RP3BetaModel(_ItemModel):
    def save(self, path: str | PathLike[str]) -> None:
        _storage.save_rp3(path, _matrix(self.weights))

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "RP3BetaModel":
        return cls(_storage.load_rp3(path))


def fit_rp3beta(x: csr_matrix, *, beta: float) -> RP3BetaModel:
    """Fit binary RP3beta with alpha one and no history-length scaling at prediction."""
    if not np.isscalar(beta) or np.asarray(beta).dtype.kind not in "iuf":
        raise TypeError("expected real beta")
    beta = float(beta)
    if not 0 <= beta < np.inf:
        raise ValueError("expected finite nonnegative beta")
    _check_structure(x)
    matrix = _binary_csr(x, training=False)
    degrees = np.bincount(matrix.indices, minlength=matrix.shape[1]).astype(np.float64)
    seen = degrees > 0
    penalty = np.power(degrees, -beta, where=seen, out=np.zeros_like(degrees))
    if matrix.indices.dtype == np.int32 and matrix.indptr.dtype == np.int32:
        weights = np.zeros((degrees.size, degrees.size), dtype=np.float64)
        _native.rp3_gram(matrix.indptr, matrix.indices, weights, penalty)
    else:
        sizes = np.diff(matrix.indptr)
        inverse = np.divide(1.0, sizes, where=sizes > 0, out=np.zeros(len(sizes)))
        weighted = matrix.copy()
        weighted.data = np.repeat(inverse, sizes)
        weights = (matrix.T @ weighted).toarray(order="C")
        weights *= np.divide(1.0, degrees, where=seen, out=np.zeros_like(degrees))[
            :, None
        ]
        weights *= penalty
    return RP3BetaModel(weights)
