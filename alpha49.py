"""Pinned standard-arithmetic AlphaTensor programs, parsed as data only."""

import io
import pickletools
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from flow49 import require

REV = "1949163da3bef7e3eb268a3ac015fd1c2dbfc767"
SHA = "4d59571a2537a9472e8229176d5ebe2925f3e041ad403c095b41853026caec33"
URL = f"https://raw.githubusercontent.com/google-deepmind/alphatensor/{REV}/algorithms/factorizations_r.npz"
CACHE = Path(__file__).resolve().parent / "bench-out" / "alpha49.npz"


def archive():
    if CACHE.is_file():
        data = CACHE.read_bytes()
    else:
        from svcomp43 import fetch

        data = fetch(URL)
    require(sha256(data).hexdigest() == SHA, "unexpected upstream archive")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if not CACHE.exists():
        CACHE.write_bytes(data)
    return data


def factors(raw, rows):
    if b"'|O'" not in raw[:80]:
        return tuple(np.load(io.BytesIO(raw), allow_pickle=False))
    # Only the pinned archive. Read numeric payloads, never execute pickle.
    ops = list(pickletools.genops(raw[128:]))
    meta = [a for op, a, _ in ops if op.name == "BINUNICODE"]
    require(
        meta in (["O8", "|", "i4", "<"], ["O8", "|", "i8", "<"], ["O8", "|", "f8", "<"]),
        "array dtype",
    )
    parts = []
    for i, (op, a, _) in enumerate(ops):
        if op.name not in ("BINBYTES", "SHORT_BINBYTES") or len(a) == 1:
            continue
        require(ops[i - 1][0].name == "NEWFALSE", "expected C order")
        parts.append(np.frombuffer(a, dtype="<" + meta[2]).reshape(rows[len(parts)], -1))
    require(len(parts) == 3, "three factors")
    return tuple(parts)


def clear(a):
    for scale in (1, 2, 4, 8, 16, 32, 64, 128):
        v = a * scale
        if np.max(np.abs(v)) <= 4096 and np.array_equal(v, v.astype(np.int64)):
            return np.ascontiguousarray(v, dtype=np.int64), scale
    raise ValueError("non-dyadic coefficient")


def programs(data):
    require(sha256(data).hexdigest() == SHA, "input binding")
    with ZipFile(io.BytesIO(data)) as f:
        for filename in f.namelist():
            key = filename.removesuffix(".npy")
            m, k, n = map(int, key.split(","))
            rows = m * k, k * n, n * m
            u, v, w = factors(f.read(filename), rows)
            rank = u.shape[1]
            require([a.shape for a in (u, v, w)] == [(r, rank) for r in rows], "factor shapes")
            (u, s1), (v, s2), (w, s3) = map(clear, (u, v, w))
            yield key, (m, k, n), s1 * s2 * s3, {"U": u.T, "V": v.T, "W": w}


def source(dims, scale):
    m, k, n = dims
    return f"""inputs = {{"x": ({m},{k}), "y": ({k},{n})}}
def reference(x,y):
    return {scale} * permute(x @ y, (1,0))
def candidate(x,y):
    a = U @ reshape(x, ({m * k},1))
    b = V @ reshape(y, ({k * n},1))
    return reshape(W @ (a*b), ({n},{m}))
"""


def coefficients(dims, scale, weights):
    """Independent sparse exact oracle. One row per pair of matrix entries."""
    from scipy.sparse import csr_matrix

    m, k, n = dims
    u, v, w = (weights[name] for name in ("U", "V", "W"))
    # Use nonzero products only. Accumulate under a proved int64 bound.
    require(
        int(np.max(np.abs(u))) * int(np.max(np.abs(v))) * int(np.max(np.abs(w))) * len(u) < 1 << 63,
        "coefficient budget",
    )
    r1, i = u.nonzero()
    _, j = v.nonzero()
    nu = np.count_nonzero(u, axis=1)
    nv = np.count_nonzero(v, axis=1)
    ids = np.repeat(r1, nv[r1])
    lhs = np.repeat(i, nv[r1])
    offsets = np.cumsum(nu * nv) - nu * nv
    rhs = j[(np.cumsum(nv) - nv)[ids] + (np.arange(ids.size) - offsets[ids]) % nv[ids]]
    data = u[ids, lhs] * v[ids, rhs]
    xy = csr_matrix((data, (lhs * (k * n) + rhs, ids)), shape=(m * k * k * n, len(u)))
    result = (xy @ csr_matrix(w.T)).tocoo()
    result.eliminate_zeros()
    i, j = np.divmod(result.row, k * n)
    return bool(
        result.nnz == m * k * n
        and np.all(result.data == scale)
        and np.all(i % k == j // n)
        and np.all(result.col == (j % n) * m + i // k)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export one standard-arithmetic program and its weights"
    )
    parser.add_argument("key", help="matrix dimensions, e.g. 3,4,5")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    for key, dims, scale, weights in programs(archive()):
        if key == args.key:
            args.out.mkdir()
            (args.out / "program.rv").write_text(source(dims, scale), encoding="utf8", newline="\n")
            np.savez(args.out / "factors.npz", **weights)
            print("Fawzi et al. (2022), AlphaTensor, Apache-2.0", URL)
            break
    else:
        parser.error("dimensions absent from the pinned archive")
