import hashlib
import os
import stat
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray

_MAGIC = b"CPRALS26"
_RP3_MAGIC = b"CPRRP3BT"
_VERSION = 1
_HEADER = struct.Struct("<8sIQQQ")
_FLOAT = np.dtype("<f8")


def save(
    path: str | os.PathLike[str], users: NDArray[np.float64], items: NDArray[np.float64]
) -> None:
    header = _HEADER.pack(_MAGIC, _VERSION, len(users), len(items), users.shape[1])
    _write(path, header, (users, items))


def save_rp3(path: str | os.PathLike[str], weights: NDArray[np.float64]) -> None:
    if len(weights) != weights.shape[1]:
        raise ValueError("expected square RP3beta weights")
    header = _HEADER.pack(_RP3_MAGIC, _VERSION, len(weights), 0, weights.shape[1])
    _write(path, header, (weights,))


def _write(
    path: str | os.PathLike[str], header: bytes, blocks: tuple[NDArray[np.float64], ...]
) -> None:
    target = os.fspath(path)
    digest = hashlib.sha256(header)
    with NamedTemporaryFile(dir=os.path.dirname(target)) as stream:
        stream.write(header)
        for factors in blocks:
            block = np.ascontiguousarray(factors, dtype=_FLOAT)
            digest.update(block)
            stream.write(block)
        stream.write(digest.digest())
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, target)


def _open_readonly(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def load(
    path: str | os.PathLike[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    factors, users = _read(path, _MAGIC)
    return factors[:users], factors[users:]


def load_rp3(path: str | os.PathLike[str]) -> NDArray[np.float64]:
    return _read(path, _RP3_MAGIC)[0]


def _read(
    path: str | os.PathLike[str], expected: bytes
) -> tuple[NDArray[np.float64], int]:
    with open(os.fspath(path), "rb", opener=_open_readonly) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular model file")
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("truncated model header")
        magic, version, users, items, width = _HEADER.unpack(header)
        if magic != expected:
            raise ValueError("invalid model header")
        if version != _VERSION:
            raise ValueError("unsupported model version")
        digest = hashlib.sha256(header)
        count = (users + items) * width
        size = _HEADER.size + count * _FLOAT.itemsize + digest.digest_size
        if magic == _RP3_MAGIC:
            if items != 0 or users != width:
                raise ValueError("invalid RP3beta dimensions")
        elif not items:
            raise ValueError("invalid item count")
        if not min(users, width) or info.st_size != size:
            raise ValueError("invalid model dimensions or length")
        data = np.fromfile(stream, dtype=_FLOAT, count=count)
        digest.update(data)
        if data.size != count or stream.read(digest.digest_size + 1) != digest.digest():
            raise ValueError("corrupt model")
    return data.reshape(users + items, width), users
