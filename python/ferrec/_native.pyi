from collections.abc import Iterable, Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Initial: TypeAlias = NDArray[np.float64] | list[list[float]]

class Pool:
    def __init__(self, threads: int) -> None: ...
    @property
    def threads(self) -> int: ...

class Ranker:
    def batch(
        self,
        users: list[int],
        ptr: list[int] | NDArray[np.int32],
        ids: list[int] | NDArray[np.int32],
        k: int,
        pool: Pool | None,
    ) -> list[tuple[list[int], list[float]]]: ...
    def __init__(self, users: list[list[float]], items: list[list[float]]) -> None: ...
    @property
    def users(self) -> list[list[float]]: ...
    @property
    def items(self) -> list[list[float]]: ...
    def top_csr(
        self, user: int, ids: object, data: object, k: int
    ) -> tuple[list[int], list[float]] | None: ...
    def top(
        self, user: int, known: list[int], k: int
    ) -> tuple[list[int], list[float]]: ...

def train(
    ptr: Sequence[int],
    ids: Sequence[int],
    data: Sequence[float],
    items: Initial,
    reg: float,
    iterations: int,
    *,
    pool: Pool | None = None,
    cg: tuple[Initial, int] | None = None,
) -> Ranker: ...
def train_bpr(
    ptr: Sequence[int],
    ids: Sequence[int],
    users: Initial,
    items: Initial,
    samples: Iterable[NDArray[np.int64]],
    options: tuple[float, float, bool],
) -> Ranker: ...
def ease_gram(
    ptr: NDArray[np.int32], ids: NDArray[np.int32], out: NDArray[np.float64]
) -> None: ...
def ease_one(
    ids: NDArray[np.int32],
    data: NDArray[np.float32] | NDArray[np.float64],
    weights: NDArray[np.float64],
    k: int,
) -> tuple[list[int], list[float]]: ...
def ease_batch(
    ptr: NDArray[np.int32],
    ids: NDArray[np.int32],
    weights: NDArray[np.float64],
    k: int,
) -> list[tuple[list[int], list[float]]]: ...
def normalize_inverse(weights: NDArray[np.float64]) -> None: ...
def rp3_gram(
    ptr: NDArray[np.int32],
    ids: NDArray[np.int32],
    out: NDArray[np.float64],
    penalty: NDArray[np.float64],
) -> None: ...
