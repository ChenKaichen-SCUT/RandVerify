"""Single-run M4.5 source, routing and official-label experiments."""

import json
import sys
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from bench_batch44 import prefixes
from bench_c import ROOT, cold
from bench_m42 import hashes
from c_clang import cfg_counts, compile_units
from svcomp43 import GROUPS, tasks
from verify_c import verify_c

EX = ROOT / "examples" / "c" / "m45"


def ledger():
    return {s: (EX / s).read_text(encoding="utf-8") for s in ("ledger.c", "account.c", "account.h")}


def family(size):
    """The same unbounded two-branch transformer with a growing set of post-loop clients."""
    src = ledger()
    start = src["ledger.c"].split("    unsigned a = payout")[0]
    body = ["extern unsigned nondet_uint(void);", start, "    unsigned s=0u,l=0u,r=0u,t=0u,sum=0u;"]
    for j in range(size):
        v = "l" if j % 2 else "r"
        body.extend(
            [
                "    t=nondet_uint();",
                "    s+=t;",
                f"    {v}+=3u*t;",
                "    sum+=payout(42u,z-3u*x+l+r-combine(s,5u*y));",
            ]
        )
    body.extend(["    return sum+11u/(z-w-2u*x-3u*y);", "}", ""])
    src["ledger.c"] = "\n".join(body)
    return src


def calibrate():
    """Freeze a cost estimate from M4.4 only. No M4.5 labels or timings used."""
    data = json.loads((ROOT / "m44-batch.json").read_text(encoding="utf-8"))
    rows = [
        c["results"]
        for c in data["cases"]
        if c["frontend"] == "builtin"
        and c["fault"] is None
        and c["results"]["auto"]["affine_batch"]["random_rows"]
    ]

    def work(r):
        return r["affine_batch"]["exact_work"]

    a, b = [r["exact"] for r in rows[-2:]]
    tau = (b["screen_ms"] - a["screen_ms"]) / (work(b) - work(a))
    samples = []
    for row in rows:
        e, r = row["exact"], row["auto"]
        meta = r["affine_batch"]
        price = work(e) - work(r) + (r["screen_ms"] - e["screen_ms"]) / tau
        samples.append(price / (meta["nodes"] + meta["goals"]))
    return {"ms_per_visit": tau, "ratios": samples, "coefficient": round(median(samples))}


def cases():
    yield (
        "ledger",
        2,
        "builtin",
        False,
        ledger(),
        ["auto", "random", "exact", "smt", "no_discovery", "off", "inlined"],
    )
    yield "ledger", 2, "builtin", True, ledger(), ["auto", "random", "exact"]
    for n in (8, 64, 256, 512):
        yield "joint", n, "builtin", False, family(n), ["auto", "random", "exact"]
    yield "joint", 512, "clang", False, family(512), ["auto", "exact", "random"]
    for n in (8, 64, 96, 256, 640):
        yield "prefix", n, "builtin", False, prefixes(n), ["auto", "exact", "random"]
    yield "prefix", 64, "builtin", True, prefixes(64, 31), ["auto", "random", "exact"]


def labeled():
    # These tasks have reachability labels, not per-division ground truth.
    for meta, src in tasks(GROUPS[0]):
        with compile_units({meta["src"]: src}, data_model=meta["data_model"], reach=True) as (
            u,
            _,
            _,
        ):
            r = verify_c(u, property_kind="unreach-call", unwind=3, delta=Fraction(1, 10**13))
        expected = meta["properties"]["unreach-call.prp"]
        yield {
            "task": meta["task"],
            "sha256": meta["sha256"],
            "expected": expected,
            "verdict": r["verdict"],
            "error_upper": r.get("error_upper"),
            "attempts": r["attempts"],
            "discovery": [i["discovery"] for i in r.get("induction", [])],
        }


def shared_compilation():
    src = family(512)
    start = perf_counter()
    with compile_units(src) as (units, modules, compiler):
        compiler["cfg"] = cfg_counts(modules)
        shared = round((perf_counter() - start) * 1000, 3)
        results = {}
        for mode in ("adaptive", "exact"):
            results[mode] = verify_c(
                units, "ledger", mode=mode, unwind=0, timeout_ms=500, term_budget=2000000
            )
    return {
        "size": 512,
        "hashes": hashes(src),
        "shared_ms": shared,
        "compiler": compiler,
        "results": results,
    }


def run(path):
    report = {"calibration": calibrate(), "cases": [], "official": []}
    methods = {
        "auto": [],
        "online": ["--batch", "online"],
        "random": ["--batch", "random"],
        "exact": ["--exact"],
        "smt": ["--smt"],
        "no_discovery": ["--discovery", "off"],
        "off": ["--batch", "off"],
        "inlined": ["--no-summaries"],
    }
    for idx, (kind, n, frontend, broken, src, configs) in enumerate(cases()):
        row = {
            "family": kind,
            "size": n,
            "frontend": frontend,
            "broken": broken,
            "hashes": hashes(src),
            "results": {},
        }
        args = [
            "--frontend",
            frontend,
            "--timeout-ms",
            "500",
            "--term-budget",
            "2000000",
            "--unwind",
            "2" if broken else "0",
            "--delta",
            "1e-12",
        ]
        if kind != "prefix":
            args.extend(["--entry", "ledger"])
            if broken:
                args.append("-DBROKEN")
        with TemporaryDirectory(dir=ROOT) as tmp:
            files = []
            for name, s in src.items():
                p = Path(tmp) / name
                p.write_text(s, encoding="utf-8", newline="\n")
                files.append(str(p.relative_to(ROOT)))
            # The online-only pilot was measured before adding the certified floor.
            order = configs if idx % 2 == 0 else reversed(configs)
            labels = ["online" if k == "auto" else k for k in order]
            for label in [*labels, "auto"]:
                r = cold(
                    [sys.executable, "-B", "verify_c.py", *files, *args, *methods[label]], label
                )
                print(
                    kind,
                    n,
                    frontend,
                    broken,
                    label,
                    r["verdict"],
                    r.get("screen_ms"),
                    r.get("process_ms"),
                    r.get("affine_batch", {}).get("random_rows"),
                    r.get("reason"),
                    flush=True,
                )
                row["results"][label] = r
        report["cases"].append(row)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    report["official"] = list(labeled())
    report["shared"] = shared_compilation()
    print("Official tasks", [(r["expected"], r["verdict"]) for r in report["official"]])
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
