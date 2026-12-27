import hashlib
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ferrec as cp
import numpy as np
import pytest
from scipy.sparse import csr_matrix


def history():
    return csr_matrix(
        [[1, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32
    )


def predictions(model):
    x = history()
    users = [3, 2, 0, 1, 0]
    batch = model.recommend_batch(users, x[users], 3, num_threads=2)
    result = [model.user_factors.tobytes().hex(), model.item_factors.tobytes().hex()]
    for user, (ids, scores) in zip(users, batch, strict=True):
        a, b = model.recommend(user, x[user], 3)
        assert ids.tobytes() == a.tobytes()
        assert scores.tobytes() == b.tobytes()
        result.append([ids.tolist(), scores.tobytes().hex()])
    return result


@pytest.mark.parametrize("cg", [False, True])
def test_new_process(tmp_path, cg):
    model = cp.fit(history(), factors=5, iterations=2, use_cg=cg, num_threads=2, seed=3)
    path = tmp_path / "model-β"
    expected = predictions(model)
    model.save(path)
    output = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), str(path)], cwd=tmp_path
    )
    assert json.loads(output) == expected


def pack(body):
    return body + hashlib.sha256(body).digest()


def test_exact_format(tmp_path):
    path = tmp_path / "model.bin"
    values = [np.nextafter(1.0, 2.0), -0.0, 1.0, np.nextafter(0.0, 1.0), -2.0, 3.0]
    raw = pack(struct.pack("<8sIQQQ6d", b"CPRALS26", 1, 1, 2, 2, *values))
    model = cp.Model([values[:2]], np.array(values[2:]).reshape(2, 2))
    model.save(str(path))
    assert path.read_bytes() == raw
    restored = cp.Model.load(path)
    assert restored.user_factors.tobytes() == model.user_factors.tobytes()
    assert restored.item_factors.tobytes() == model.item_factors.tobytes()


def test_exclusive_save(tmp_path):
    model = cp.Model([[1]], [[2]])
    target = tmp_path / "data"
    target.write_bytes(b"existing")
    link = tmp_path / "link"
    link.symlink_to(target)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    for path in (target, link, dangling):
        with pytest.raises(FileExistsError):
            model.save(path)
    assert target.read_bytes() == b"existing"
    assert not (tmp_path / "missing").exists()
    assert set(tmp_path.iterdir()) == {target, link, dangling}


def test_concurrent_save(tmp_path):
    path = tmp_path / "new"

    def attempt(i):
        try:
            cp.Model([[i]], [[i]]).save(path)
            return i
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        winners = [i for i in pool.map(attempt, range(1, 9)) if i is not None]
    assert len(winners) == 1
    saved = cp.Model.load(path)
    assert saved.user_factors.item() == saved.item_factors.item() == winners[0]
    assert list(tmp_path.iterdir()) == [path]


def test_regular_file_only():
    with pytest.raises(ValueError):
        cp.Model.load(os.devnull)


def test_invalid_files(tmp_path):
    header = struct.pack("<8sIQQQ", b"CPRALS26", 1, 1, 1, 1)
    body = header + struct.pack("<2d", 1.0, 2.0)
    valid = pack(body)
    for i, raw in enumerate(
        [
            b"",
            b"unrelated",
            valid[:-1],
            valid + b"x",
            valid[:-1] + bytes([valid[-1] ^ 1]),
            valid[:36] + bytes([valid[36] ^ 1]) + valid[37:],
            pack(b"XXXXXXXX" + body[8:]),
            pack(body[:8] + struct.pack("<I", 2) + body[12:]),
            pack(header[:12] + struct.pack("<3Q", 0, 2, 1) + body[36:]),
            pack(header[:12] + struct.pack("<3Q", 2**63, 1, 2) + body[36:]),
            pack(header + struct.pack("<2d", float("nan"), 1.0)),
            pack(header + struct.pack("<2d", 0.0, float("inf"))),
        ]
    ):
        p = tmp_path / str(i)
        p.write_bytes(raw)
        with pytest.raises(ValueError):
            cp.Model.load(p)
    with pytest.raises(FileNotFoundError):
        cp.Model.load(tmp_path / "absent")


if __name__ == "__main__":
    print(json.dumps(predictions(cp.Model.load(sys.argv[1]))))
