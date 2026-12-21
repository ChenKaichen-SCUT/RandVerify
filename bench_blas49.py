"""Optimized one-thread FP64 recomputation as a timing reference, never as a proof."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from bench49 import BUDGET, ROOT, make_case, optimized, timed
from flow49 import parse, require
from verify_flow import verify

LARGE = {"branches": 2048, "matrix": 2560, "tensor": 1024}


def large():
    cases = []
    with threadpool_limits(limits=1, user_api="blas"):
        require(
            any(x["user_api"] == "blas" and x["num_threads"] == 1 for x in threadpool_info()),
            "BLAS",
        )
        for kind, n in LARGE.items():
            src, w = make_case(kind, n)
            d = verify(src, w, "random", BUDGET)
            same, blas_ms = timed(recompute, kind, n, w)
            exact, ms = timed(optimized, kind, n, w)
            require(d["verdict"] == "PROBABLY_VALID" and exact and same, "control mismatch")
            print(kind, n, ms, blas_ms, d["total_ms"], flush=True)
            cases.append(
                {
                    "kind": kind,
                    "n": n,
                    "random": d,
                    "exact": exact,
                    "specialist_ms": ms,
                    "fp64_ms": blas_ms,
                    "matched": same,
                }
            )
    return {"threads": 1, "cases": cases}


def recompute(kind, n, w):
    def fp(x):
        return x.astype(np.float64)

    if kind == "matrix":
        return np.array_equal(fp(w["A"]) @ fp(w["B"]), w["C"])
    if kind == "branches":
        a = np.concatenate([w[f"A{i}"] for i in range(n)], axis=1, dtype=np.float64)
        b = np.concatenate([w[f"B{i}"] for i in range(n)], axis=0, dtype=np.float64)
        c = a @ b
        c[np.diag_indices(n)] += 1
        return np.array_equal(c, w["C"])
    return all(np.array_equal(fp(w[f"B{i}"]) @ fp(w[f"A{i}"]), w[f"C{i}"]) for i in range(3))


def run():
    cases = json.loads((ROOT / "m49-synthetic.json").read_text(encoding="utf8"))["cases"]
    results = []
    with threadpool_limits(limits=1, user_api="blas"):
        blas = [
            {k: x[k] for k in ("internal_api", "version", "num_threads", "architecture") if k in x}
            for x in threadpool_info()
            if x["user_api"] == "blas"
        ]
        require(blas and all(b["num_threads"] == 1 for b in blas), "expected single-thread BLAS")
        for c in cases:
            kind, n = c["kind"], c["n"]
            src, w = make_case(kind, n)
            key = parse(src, w).fingerprint()
            require(key == c["random"]["graph"], "different input")
            same, ms = timed(recompute, kind, n, w)
            print(kind, n, ms, same, flush=True)
            results.append({"graph": key, "ms": ms, "matched": same})
    return {"blas": blas, "cases": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--large", action="store_true")
    args = p.parse_args()
    args.out.write_text(
        json.dumps(large() if args.large else run(), indent=2) + "\n", encoding="utf8", newline="\n"
    )
