"""Run on Linux with Python 3.12: python compare_ml1m.py ratings.dat."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_info


def split(events):
    cutoff = np.sort(events[:, 3])[len(events) * 4 // 5]
    positive = events[events[:, 2] >= 4]
    past = positive[positive[:, 3] < cutoff]
    users, u = np.unique(past[:, 0], return_inverse=True)
    items, i = np.unique(past[:, 1], return_inverse=True)
    x = csr_matrix((np.ones(len(u)), (u, i)))
    uid = dict(zip(users, range(len(users))))
    iid = dict(zip(items, range(len(items))))
    truth = {}
    for user, item, _, _ in positive[positive[:, 3] >= cutoff]:
        if user in uid and item in iid and not x[uid[user], iid[item]]:
            truth.setdefault(uid[user], set()).add(iid[item])
    return x, truth


def metrics(ids, truth):
    w = 1 / np.log2(np.arange(2, 12))
    hit = np.array([i in truth for i in ids])
    return hit.sum() / len(truth), hit @ w / w[: len(truth)].sum()


def schedule():
    for algo in ("ALS", "BPR"):
        for seed in (42, 43, 44):
            for order in (("implicit", "ferrec"), ("ferrec", "implicit")):
                yield algo, seed, order


def check(known, ids, scores):
    if (
        ids.shape != (known.shape[0], 10)
        or scores.shape != ids.shape
        or not np.isfinite(scores).all()
        or (np.diff(scores) > 0).any()
        or ids.min() < 0
        or ids.max() >= known.shape[1]
        or (np.diff(np.sort(ids)) == 0).any()
        or known[np.arange(len(ids))[:, None], ids].count_nonzero()
    ):
        raise ValueError("Invalid top ten or known item returned")


def run(lib, algo, seed, x, truth):
    als = algo == "ALS"
    params = {"factors": 64}
    if als:
        params.update(iterations=5, regularization=0.125, alpha=10, use_cg=True)
    else:
        params.update(
            iterations=10,
            learning_rate=0.01,
            regularization=0.01,
            verify_negative_samples=True,
        )
    if lib == "implicit":
        from implicit.cpu.als import AlternatingLeastSquares
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        cls = AlternatingLeastSquares if als else BayesianPersonalizedRanking
        start = perf_counter()
        model = cls(**params, dtype=np.float64, random_state=seed, num_threads=1)
        if als:
            model.cg_steps = 3
        model.fit(x, show_progress=False)
    else:
        import ferrec

        if als:
            params.update(cg_steps=3, num_threads=1)
        fit = ferrec.fit if als else ferrec.fit_bpr
        start = perf_counter()
        model = fit(x, **params, seed=seed)
    seconds = perf_counter() - start
    users = np.array(list(truth))
    known = x[users]
    batch = model.recommend if lib == "implicit" else model.recommend_batch
    model.recommend(int(users[0]), known[0], 10)
    batch(users, known, 10)
    elapsed, singles = [], []
    for i, user in enumerate(users.tolist()):
        row = known[i]
        start = perf_counter()
        pair = model.recommend(user, row, 10)
        elapsed.append(perf_counter() - start)
        singles.append(pair)
    start = perf_counter()
    result = batch(users, known, 10)
    rate = len(users) / (perf_counter() - start)
    peak = int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0])
    if any(a.dtype != np.float64 for a in (model.user_factors, model.item_factors)):
        raise ValueError("Expected float64 factors")

    if any(p["num_threads"] != 1 for p in threadpool_info()):
        raise ValueError("Expected single-threaded pools")
    ids, scores = result if lib == "implicit" else map(np.stack, zip(*result))
    one, values = map(np.stack, zip(*singles))
    check(known, ids, scores)
    check(known, one, values)
    np.testing.assert_array_equal(ids, one)
    np.testing.assert_allclose(scores, values, atol=1e-10, rtol=1e-10)
    recall, ndcg = np.mean([metrics(r, t) for r, t in zip(ids, truth.values())], axis=0)
    return ids, {
        "fit_s": seconds,
        "p95_us": np.percentile(elapsed, 95) * 1e6,
        "users_s": rate,
        "peak_MiB": peak / 1024,
        "recall": recall,
        "ndcg": ndcg,
        "max_score_delta": float(np.max(np.abs(scores - values))),
    }


def summary(rows):
    return {
        key: float(fn([r[key] for r in rows]))
        for fn, keys in (
            (np.median, ("fit_s", "p95_us", "users_s", "peak_MiB")),
            (np.mean, ("recall", "ndcg")),
        )
        for key in keys
    }


def main(path):
    for key in ("OMP", "OPENBLAS", "MKL", "BLIS", "RAYON"):
        os.environ[f"{key}_NUM_THREADS"] = "1"
    x, truth = split(
        np.array(
            [line.split(b"::") for line in Path(path).read_bytes().splitlines()],
            dtype=np.int64,
        )
    )
    if (x.shape, x.nnz, len(truth), sum(map(len, truth.values()))) != (
        (5396, 3469),
        463017,
        1119,
        56065,
    ):
        raise ValueError("Expected MovieLens 1M")
    print(
        json.dumps(
            {
                "shape": x.shape,
                "train": x.nnz,
                "users": len(truth),
                "targets": sum(map(len, truth.values())),
                "versions": {
                    p: version(p)
                    for p in ("ferrec", "implicit", "numpy", "scipy", "threadpoolctl")
                },
            }
        ),
        flush=True,
    )
    seen, groups = {}, {}
    for algo, seed, order in schedule():
        ranks = []
        for lib in order:
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                ids, row = pool.submit(run, lib, algo, seed, x, truth).result()
            np.testing.assert_array_equal(seen.setdefault((algo, seed, lib), ids), ids)
            groups.setdefault((algo, lib), []).append(row)
            ranks.append(ids)
            print(
                json.dumps(dict(model=algo, seed=seed, library=lib, **row)), flush=True
            )
        a, b = ranks
        print(
            json.dumps(
                {
                    "model": algo,
                    "seed": seed,
                    "exact": int((a == b).all(1).sum()),
                    "overlap": float(
                        np.mean([len(set(i) & set(j)) for i, j in zip(a, b)])
                    ),
                }
            ),
            flush=True,
        )

    for (algo, lib), rows in groups.items():
        print(json.dumps({"model": algo, "library": lib, "summary": summary(rows)}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python compare_ml1m.py ratings.dat")
    main(sys.argv[1])
