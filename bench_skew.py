"""Supplement to the M2 experiment: fixed shared-guard count, varying degree."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from bench_m2 import once, BUDGET, DELTA
from cases import skew
from frontend import Program


def measure():
    results = {}
    for n in (1, 4, 8, 12, 16, 32, 128):
        text = skew(n)
        start = perf_counter()
        p = Program(text)
        row = {"frontend_ms": round(1000*(perf_counter()-start),4), "nodes": len(p.nodes)}
        row["methods"] = {m: once(p,text,m,None) for m in ("adaptive","m1","adaptive-exact","random")}
        results[str(n)] = row
        if any(r["verdict"]=="FAIL" for r in row["methods"].values()):
            raise AssertionError(n)
    return {"limit":BUDGET, "delta":DELTA, "repeats":1, "guards":6, "cases":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        results = measure()
        f.write(json.dumps(results, indent=2)+"\n")
        for n,row in results["cases"].items():
            print(n, [(key,x["verdict"],x["ms"]) for key,x in row["methods"].items()])
