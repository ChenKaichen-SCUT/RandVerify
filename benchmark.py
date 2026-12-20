"""Median wall-clock timings. No user source is executed. Results are in JSON."""
import argparse
import gc
import json
import platform
import statistics
import sysconfig
from pathlib import Path
from time import perf_counter
import z3
import cases
from frontend import Program, Unknown
from engine import exact, probabilistic
from polynomial import auto, expand


def measure(repeats=3, timeout=1500, library=None):
    sources = [(f.__name__ + str(n), f(n), []) for f, n in (
        (cases.ledger, 4096), (cases.guarded, 2048), (cases.network, 128), (cases.router, 256),
        (cases.rare, 64), (cases.overlap, 12))]
    if library:
        source = Path(__file__).with_name("examples") / "fonttools_contract.py"
        sources += [("fonttools", source.read_text(encoding="utf-8"),
                     [library.read_text(encoding="utf-8")])]
    calendar = Path(sysconfig.get_path("stdlib")) / "calendar.py"
    if calendar.exists() and "def _nextmonth(" in calendar.read_text(encoding="utf-8"):
        source = Path(__file__).with_name("examples") / "calendar_contract.py"
        sources += [("calendar", source.read_text(encoding="utf-8"),
                     [calendar.read_text(encoding="utf-8")])]
    result = {"python": platform.python_version(), "platform": platform.system(),
              "z3": z3.get_version_string(), "repeats": repeats, "z3_check_ms": timeout,
              "state_cap": 500_000, "expand_work_cap": 500_000,
              "expand_network_work_cap": 2_000_000, "cases": {}}
    exact(Program("def verify(x: int): assert x == x"))  # load solver once
    for name, text, libraries in sources:
        methods = {
            "all": lambda p: probabilistic(p, timeout_ms=timeout),
            "expand": lambda p: expand(p, 2_000_000 if name.startswith("network") else 500_000, timeout),
            "z3": lambda p: exact(p, timeout),
            "auto": lambda p: auto(p, timeout_ms=timeout)}
        if name.startswith("ledger"):
            methods["sample"] = lambda p: probabilistic(p, eps="0.01", delta="0.01")
        arr = []
        for rep in range(repeats):
            gc.collect()
            start = perf_counter()
            p = Program(text, libraries=libraries)
            front = (perf_counter()-start)*1000
            row = {"frontend_ms": round(front, 4)}
            names = list(methods)
            for method in names[rep % len(names):] + names[:rep % len(names)]:
                gc.collect()
                start = perf_counter()
                try:
                    r = methods[method](p)
                except Unknown as exc:
                    r = {"verdict": "UNKNOWN", "reason": str(exc)}
                elapsed = (perf_counter()-start)*1000
                r.pop("witness", None)
                row[method] = {"kernel_ms": round(elapsed, 4),
                               "end_to_end_ms": round(front + elapsed, 4), **r}
                expected = "FAIL" if name == "rare64" else "PASS"
                if r["verdict"] != "UNKNOWN" and (r["verdict"] == "FAIL") != (expected == "FAIL"):
                    raise AssertionError((name, r))
                if method == "auto" and r["verdict"] == "UNKNOWN":
                    raise AssertionError((name, r))
            arr.append(row)
        med = {}
        for method in methods:
            med[method] = {k: statistics.median(r[method][k] for r in arr)
                           for k in ["kernel_ms", "end_to_end_ms"]}
            med[method]["verdicts"] = sorted({r[method]["verdict"] for r in arr})
        result["cases"][name] = {
            "lines": len(text.splitlines()), "library_lines": sum(len(t.splitlines()) for t in libraries),
            "nodes": len(p.nodes), "assertions": len(p.obligations), "flags": len(p.flags),
            "median_frontend_ms": statistics.median(r["frontend_ms"] for r in arr),
            "median": med, "runs": arr}
        print(name, "median ms incl. frontend:", " ".join(
            f"{m}={v['end_to_end_ms']:.2f}({','.join(v['verdicts'])})"
            for m, v in med.items()), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout-ms", type=int, default=1500)
    parser.add_argument("--fonttools", type=Path, help="path to fontTools/misc/arrayTools.py")
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    data = measure(args.repeats, args.timeout_ms, args.fonttools)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
