import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

K = 10
PARAMS = {"factors": 16, "iterations": 5, "regularization": 0.125, "alpha": 10}


def split(events, cutoff):
    positives = events[events[:, 2] >= 4]
    past = positives[positives[:, 3] < cutoff]
    users, u = np.unique(past[:, 0], return_inverse=True)
    items, i = np.unique(past[:, 1], return_inverse=True)
    train = csr_matrix(
        (np.ones(len(u), dtype=np.float32), (u, i)), shape=(len(users), len(items))
    )
    uid = dict(zip(users, range(len(users))))
    iid = dict(zip(items, range(len(items))))
    truth = {}
    future = positives[positives[:, 3] >= cutoff]
    stats = {
        "events": len(events),
        "cutoff": int(cutoff),
        "shape": train.shape,
        "train": train.nnz,
        "future": len(future),
        "unseen_user": 0,
        "unseen_item": 0,
        "known": 0,
    }
    for user, item, _, _ in future:
        if user not in uid:
            stats["unseen_user"] += 1
        elif item not in iid:
            stats["unseen_item"] += 1
        elif train[uid[user], iid[item]]:
            stats["known"] += 1
        else:
            truth.setdefault(uid[user], set()).add(iid[item])
    stats.update(evaluated=len(truth), targets=sum(map(len, truth.values())))
    return train, truth, stats


def metrics(ids, truth):
    weights = 1 / np.log2(np.arange(len(ids)) + 2)
    hits = np.array([i in truth for i in ids])
    return hits.sum() / len(truth), hits @ weights / weights[: len(truth)].sum()


def run(path, limit):
    events = np.array(
        [line.split(b"::") for line in Path(path).read_bytes().splitlines()],
        dtype=np.int64,
    )
    if limit:
        events = events[events[:, 0] <= limit]
    cutoff = np.sort(events[:, 3])[len(events) * 4 // 5]
    train, truth, stats = split(events, cutoff)
    print(json.dumps(stats), flush=True)
    assert truth and train.shape[1] - max(np.diff(train.indptr)) >= K
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_npz(root / "matrix.npz", train)
        (root / "test.json").write_text(
            json.dumps({u: sorted(t) for u, t in truth.items()})
        )
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            BLIS_NUM_THREADS="1",
        )
        for mode in ("implicit", "rust", "shared"):
            subprocess.run(
                [sys.executable, __file__, "worker", tmp, mode], check=True, env=env
            )


def worker(root, mode):
    if mode == "implicit":
        from implicit.cpu.als import AlternatingLeastSquares
    else:
        import ferrec as cp
    train = load_npz(root / "matrix.npz")
    truth = {
        int(u): set(t) for u, t in json.loads((root / "test.json").read_text()).items()
    }
    reference = root / "reference.npz"
    start = perf_counter()
    if mode == "implicit":
        model = AlternatingLeastSquares(
            **PARAMS, random_state=42, num_threads=1, use_cg=False, dtype=np.float64
        )
        model.fit(train, show_progress=False)
    elif mode == "rust":
        model = cp.fit(train, **PARAMS, seed=42)
    else:
        ref = np.load(reference)
        model = cp.Model(ref["users"], ref["items"])
    seconds = perf_counter() - start
    for u in list(truth)[:20]:
        model.recommend(u, train[u], K)
    elapsed, ranking, values, quality = [], [], [], []
    for u, t in truth.items():
        row = train[u]
        start = perf_counter()
        ids, scores = model.recommend(u, row, K)
        elapsed.append(perf_counter() - start)
        assert len(set(ids)) == K and not set(ids).intersection(row.indices)
        ranking.append(ids)
        values.append(scores)
        quality.append(metrics(ids, t))
    result = {
        "mode": mode,
        "fit_s": seconds if mode != "shared" else None,
        "p95_us": np.percentile(elapsed, 95) * 1e6,
        "peak_MiB": int(
            Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]
        )
        / 1024,
    }
    result["recall"], result["ndcg"] = np.mean(quality, axis=0)
    if mode == "implicit":
        np.savez(
            reference,
            users=model.user_factors,
            items=model.item_factors,
            ids=ranking,
            scores=values,
        )
    if mode == "shared":
        result.update(compare(ref, ranking, values))
    print(json.dumps(result), flush=True)


def compare(ref, ranking, values):
    errors = []
    for ids, scores, other_ids, other_scores in zip(
        ref["ids"], ref["scores"], ranking, values, strict=True
    ):
        expected = dict(zip(ids, scores, strict=True))
        errors.extend(
            float(abs(expected[i] - score))
            for i, score in zip(other_ids, other_scores, strict=True)
            if i in expected
        )
    return {
        "exact": int((ref["ids"] == ranking).all(axis=1).sum()),
        "overlap": len(errors),
        "max_score_error": max(errors, default=None),
    }


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        run(sys.argv[1], int(sys.argv[2]))
