"""One process per (case, method), one run, exact comparators and native replay."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback

import cases
from dafny_export import method as dafny_method
from engine import exact
from frontend import Program, Unknown
from hybrid import verify_vcs

ROOT = Path(__file__).resolve().parent
NAMES = ("settlement", "guarded2048", "ledger4096", "network128", "router256",
         "overlap12", "mixed16", "mixed128", "rare64", "mixed16_fault",
         "sympy3", "sympy4", "sympy6", "sympy8", "sympy12", "sympy20", "sympy6_fault",
         "inductive8", "inductive14", "inductive256")
BAD = {"rare64", "mixed16_fault", "sympy6_fault"}
METHODS = ("hybrid", "deterministic", "z3", "cvc5", "dafny")
MAX_DAFNY_NODES = 20000
WALL_SECONDS = 20


def mixed(n, fault=False):
    body = cases.network(n) + "\n".join(cases.overlap(12).splitlines()[1:]) + "\n"
    return body + f"""    if x == y:
        assert x == y, "comparison needs its actual semantics"
    if x >= 0:
        if y <= {"x + 1" if fault else "x"}:
            assert x - y >= 0, "debit fits balance"
"""


def fixture(name):
    """Only built-in fixtures. Do not use the native runner with arbitrary files."""
    if name.startswith("sympy"):
        import sympy_case
        n = int(name[5:].split("_")[0])
        fault = name.endswith("_fault")
        sympy_case.checked_library()
        return lambda: sympy_case.build(n, fault), None
    if name == "settlement":
        src = (ROOT / "examples/settlement.py").read_text(encoding="utf-8")
    elif name.startswith("mixed"):
        src = mixed(int(name[5:].split("_")[0]), name.endswith("_fault"))
    else:
        family, size = re.fullmatch(r"([a-z]+)([0-9]+)", name).groups()
        src = cases.CASES[family](int(size))
    return lambda: Program(src), src


def native(p, name, src, result):
    witness = result["witness"]
    if name.startswith("sympy"):
        from sympy_case import native_violations
        n = int(name[5:].split("_")[0])
        m = witness["integers"]
        labels = native_violations(n, m, name.endswith("_fault"))
        if name.endswith("_fault") and native_violations(n, m):
            return False
        return bool(labels) and labels[0] == result["assertion"]
    if name == "settlement":
        # Never execute an edited local file from a benchmark harness.
        return None
    env = {"__builtins__": {"int": int, "bool": bool}}
    exec(compile(src, "<generated>", "exec", optimize=0), env)
    args = dict(witness["integers"])
    args.update(dict.fromkeys(witness["true_flags"], True))
    fn = env[p.entry]
    try:
        fn(*[args.get(k, t()) for k, t in fn.__annotations__.items()])
    except AssertionError as exc:
        return traceback.extract_tb(exc.__traceback__)[-1].lineno == result["line"]
    return False


def dafny_check(p, executable, ms):
    start = perf_counter()
    text = dafny_method(p)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "Check.dfy"
        path.write_bytes(text.encode())
        export_ms = round((perf_counter()-start)*1000, 3)
        completed = subprocess.run([executable, "verify", "Check.dfy", "--cores", "1",
                                    "--verification-time-limit", str((ms+999)//1000)],
                                   capture_output=True, cwd=folder, text=True, errors="replace",
                                   timeout=WALL_SECONDS-3)
    log = (completed.stdout + "\n" + completed.stderr).strip()
    status = "UNKNOWN"
    if completed.returncode == 0 and "1 verified, 0 errors" in log:
        status = "VALID"
    elif "assertion might not hold" in log.lower():
        status = "ALARM"  # no concrete input from this invocation
    timed = "time out" in log.lower() or "timed out" in log.lower() or "timeout" in log.lower()
    return {"verdict": status, "exit_code": completed.returncode, "export_ms": export_ms,
            "dfy_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "log": log.replace(folder, "<tmp>")[:550], "timeout": timed}


def worker(opt):
    name, mode = opt.worker
    if mode == "cvc5":
        import cvc5.pythonic
    elif mode != "dafny":
        import z3
    factory, src = fixture(name)
    start = perf_counter()
    p = factory()
    middle = perf_counter()
    limit = 2_000_000 if name.startswith(("network", "mixed", "inductive")) else 500_000
    if mode == "dafny" and len(p.nodes) > MAX_DAFNY_NODES:
        r = {"verdict": "SKIPPED", "reason": "Dafny export node cap"}
    elif mode in ("hybrid", "deterministic"):
        r = verify_vcs(p, opt.delta, deterministic=mode == "deterministic",
                       limit=limit, timeout_ms=opt.timeout_ms)
    elif mode == "dafny":
        r = dafny_check(p, opt.dafny, opt.timeout_ms)
    else:
        r = exact(p, opt.timeout_ms, backend=mode)
    end = perf_counter()
    if p.induction:
        r["induction"] = p.induction
    if r["verdict"] == "FAIL":
        r["native_replay"] = native(p, name, src, r)
    r.update(nodes=len(p.nodes), assertions=len(p.obligations),
             inputs=len(p.inputs)+len(p.flags), work_limit=limit,
             frontend_ms=round((middle-start)*1000, 3))
    if r["verdict"] != "SKIPPED":
        r.update(backend_ms=round((end-middle)*1000, 3), total_ms=round((end-start)*1000, 3))
    return r


def invoke(opt, name, mode):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", name, mode,
           "--timeout-ms", str(opt.timeout_ms), "--delta", opt.delta]
    if mode == "dafny":
        cmd.extend(["--dafny", str(opt.dafny.resolve())])
    start = perf_counter()
    try:
        child = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                               timeout=WALL_SECONDS)
        if child.returncode:
            print(child.stderr[-800:], file=sys.stderr)
            r = {"verdict": "ERROR", "exit_code": child.returncode}
        else:
            r = json.loads(child.stdout)
    except subprocess.TimeoutExpired:
        r = {"verdict": "UNKNOWN", "reason": "process wall limit"}
    r["wall_ms"] = round((perf_counter()-start)*1000, 3)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dafny", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--delta", default="1e-12")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cases", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    if opt.worker:
        if opt.worker[0] not in NAMES or opt.worker[1] not in METHODS:
            parser.error("unknown worker mode")
        try:
            print(json.dumps(worker(opt)))
        except (Unknown, subprocess.TimeoutExpired) as exc:
            reason = "Dafny process time limit" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            print(json.dumps({"verdict": "UNKNOWN", "reason": reason}))
        return
    if opt.timeout_ms <= 0:
        parser.error("positive time limit required")
    methods = opt.methods or (METHODS if opt.dafny else METHODS[:-1])
    if "dafny" in methods and not opt.dafny:
        parser.error("specify --dafny with a path to Dafny")
    if not opt.out or opt.out.exists():
        parser.error("choose a new --out filename")
    import importlib.metadata as md
    versions = {"python": platform.python_version(), "os": platform.system()}
    for pkg in ("z3-solver", "cvc5", "sympy"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    if opt.dafny:
        versions["dafny"] = subprocess.check_output([opt.dafny, "--version"], text=True).strip()
    report = {"versions": versions, "repeats": 1, "delta": opt.delta, "timeout_ms": opt.timeout_ms,
              "wall_cap_seconds": WALL_SECONDS, "dafny_node_limit": MAX_DAFNY_NODES, "cases": {}}
    failures = []
    with opt.out.open("x", encoding="utf-8", newline="\n") as file:
        for name in dict.fromkeys(opt.cases):
            row = {"expected": "violated" if name in BAD else "holds", "runs": {}}
            report["cases"][name] = row
            for method in dict.fromkeys(methods):
                result = invoke(opt, name, method)
                v = result["verdict"]
                if (v == "ERROR" or (v in ("VALID", "PROBABLY_VALID") and name in BAD)
                        or (v == "FAIL" and (name not in BAD or not result["native_replay"]))):
                    failures.append((name, method, v))
                row["runs"][method] = result
                print(name, method, v, result.get("total_ms", "-"), flush=True)
                file.seek(0)
                file.write(json.dumps(report, indent=2) + "\n")
                file.truncate()
                file.flush()
    if failures:
        raise SystemExit(f"review failed checks: {failures}")


if __name__ == "__main__":
    main()
