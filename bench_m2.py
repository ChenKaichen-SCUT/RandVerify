"""M2: one observation per configuration. No benchmark files are overwritten."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import subprocess
import inspect
import gc

import cases
from engine import exact, probabilistic
from frontend import Program, Unknown
from hybrid import verify_vcs
from milestone import dafny_check
from project import Session, manifest
from test_verifier import trusted_function

DELTA = "1e-12"
BUDGET = 500_000
TIMEOUT = 3000
HERE = Path(__file__).resolve().parent


def do_method(p, method, dafny):
    if method == "dafny":
        return dafny_check(p, dafny, TIMEOUT)
    if method in ("z3", "cvc5"):
        return exact(p, TIMEOUT, backend=method)
    if method == "random":
        # ceil(log2(10^12)) = 40, M1 guarantees just the final decision here.
        return probabilistic(p, bits=40, limit=BUDGET, timeout_ms=TIMEOUT)
    return verify_vcs(p, DELTA, limit=BUDGET, timeout_ms=TIMEOUT,
                      adaptive=method != "m1", deterministic=method == "adaptive-exact",
                      explain=True)


def once(p, source, method, dafny):
    gc.collect()
    start = perf_counter()
    try:
        out = do_method(p, method, dafny)
    except (Unknown, subprocess.TimeoutExpired) as exc:
        out = {"verdict": "UNKNOWN", "reason": "Dafny wall cap" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)}
    elapsed = (perf_counter()-start)*1000
    if out["verdict"] == "FAIL":
        fn = trusted_function(source, "verify")
        w = out["witness"]
        args = dict(w["integers"])
        args.update(dict.fromkeys(w["true_flags"], True))
        try:
            fn(*[args.get(k,t()) for k,t in fn.__annotations__.items()])
        except AssertionError:
            out["replayed"] = True
        else:
            raise AssertionError("native execution did not confirm the witness")
    out.pop("conditions", None)
    out.pop("log", None)
    if "planner" in out:
        details = out["planner"].pop("components_detail", [])
        out["sample_component"] = details[0] if details else None
    return dict(ms=round(elapsed, 4), **out)


def programs():
    for n in (8, 12, 16, 20, 64, 256, 1024):
        yield f"parity{n}", cases.parity(n)
    yield "parity12_fault", cases.parity(12, [(1,-i) for i in range(12)])
    for name, size in (("overlap", 4), ("overlap", 14), ("router", 192),
                       ("network", 96), ("guarded", 512), ("inductive", 13)):
        yield name+str(size), cases.CASES[name](size)


def service_snapshot(count=1024):
    """Each service consumes nested order data, sharing a common implementation."""
    src = {"common": """def settle(pair, charge):
    a, b = pair
    return a - charge, b + charge
"""}
    entries = []
    for k in range(count):
        area = k // 16
        src[f"rate{area}"] = f"""def cost(q, r):
    return q * r + {area}
"""
        src[f"svc{k}"] = f"""from common import settle
from rate{area} import cost

def check(order: tuple[tuple[int,int],int], price: int):
    (a, b), q = order
    fee = cost(q, price) + {k}
    left, right = settle((a, b), fee)
    assert left + right == a + b
    assert left == a - fee
    assert (q + {k}) * price == q*price + {k}*price
"""
        entries.append(f"svc{k}.check")
    return src, entries


def edit_campaign():
    src, entries = service_snapshot()
    yield "cold", src, entries
    yield "unchanged", src, entries
    changed = dict(src, rate0="def cost(q, r):\n    return q * (r+1)\n")
    yield "one_shared_module", changed, entries
    broken = dict(changed, svc4=changed["svc4"].replace("left + right ==", "left + right + 1 =="))
    yield "one_bad_contract", broken, entries
    yield "repaired", changed, entries


def summarize(r):
    entries = r.pop("entries")
    r["entry_count"] = len(entries)
    r["graphs_rebuilt"] = sum(not row["graph_hit"] for row in entries.values())
    r["nodes"] = sum(row["nodes"] for row in entries.values())
    r["graph_ms"] = round(sum(row["graph_ms"] for row in entries.values()), 3)
    r["errors"] = {k: row for k, row in entries.items() if row["verdict"] in ("FAIL","UNKNOWN")}
    if len(entries) <= 4:
        r["details"] = entries
    return r


def geometry():
    from fontTools.misc import arrayTools
    import fontTools
    if fontTools.__version__ != "4.62.0":
        raise Unknown("expected fontTools 4.62.0")
    names = ["offsetRect", "scaleRect", "insetRect", "rectArea"]
    lib = "\n".join(inspect.getsource(getattr(arrayTools, name)) for name in names)
    s = "from fontTools.misc.arrayTools import " + ", ".join(names) + "\n"
    contract = (HERE/"examples/fonttools_contract.py").read_text(encoding="utf-8")
    return {"fontTools.misc.arrayTools":lib, "geometry":s+contract}


def external(name, method):
    try:
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                 "--solver", name, method], capture_output=True, text=True,
                                timeout=12, check=True)
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"verdict": "UNKNOWN", "reason": "solver worker wall cap of 12 seconds"}


def experiments(dafny, sink, partial=None):
    import z3
    import cvc5.pythonic
    import sympy
    import fontTools
    from matrix_case import library
    library()
    meta = {"python":platform.python_version(), "os":platform.system(),
            "z3":z3.get_version_string(), "cvc5":cvc5.__version__, "sympy":sympy.__version__,
            "fontTools":fontTools.__version__, "delta":DELTA, "limit":BUDGET, "timeout_ms":TIMEOUT,
            "observations":1, "dafny":subprocess.check_output([dafny, "--version"], text=True).strip() if dafny else None}
    meta["worker_limit_seconds"] = 12
    report = {"settings": meta, "methods":{}, "incremental":{}, "matrix":{}, "external":{}}
    if partial:
        if any(meta.get(k) != v for k,v in partial["settings"].items()):
            raise ValueError("environment or benchmark configuration changed")
        report["methods"] = partial["methods"]
        report["recovery"] = partial.get("recovery","continued from partial run")
    sink(report)
    for name, text in programs():
        t0 = perf_counter()
        p = Program(text)
        front = round((perf_counter()-t0)*1000,4)
        row = {"nodes":len(p.nodes), "lines":len(text.splitlines()), "conditions":len(p.obligations),
               "frontend_ms":front, "methods":{}}
        row = report["methods"].setdefault(name,row)
        methods = ["adaptive", "adaptive-exact", "m1", "random"]
        if name in ("parity8","parity12","parity12_fault","parity64","router192"):
            methods += ["z3", "cvc5"] + (["dafny"] if dafny else [])
        for method in methods:
            if method in row["methods"]:
                continue
            out = external(name,method) if method in ("z3","cvc5") else once(p, text, method, dafny)
            row["methods"][method] = out
            sink(report)
            print(name, method, out["verdict"], out.get("ms"), flush=True)
            if out["verdict"] in ("FAIL", "VALID", "PROBABLY_VALID"):
                if (out["verdict"] == "FAIL") != name.endswith("_fault"):
                    raise AssertionError((name, method, out["verdict"]))
        sink(report)

    session = Session(DELTA)
    for name, src, entries in edit_campaign():
        r = summarize(session.check(src, entries))
        report["incremental"][name] = r
        print(name, r["verdict"], r["submitted"], r["reused"], r["total_ms"], flush=True)
        if name in ("one_shared_module", "one_bad_contract"):
            cold = summarize(Session(DELTA).check(src,entries))
            report["incremental"][name]["full_rebuild"] = cold
            if (cold["verdict"],set(cold["errors"])) != (r["verdict"],set(r["errors"])):
                raise AssertionError("incremental mismatch")
        sink(report)

    src = geometry()
    session = Session(DELTA)
    for name, sources in [("fontTools",src), ("fontTools_spec_edit",dict(src,geometry=src["geometry"].replace(
                    "assert w == x1","assert w == x1 + 1")))]:
        r = summarize(session.check(sources,["geometry.verify"]))
        report["external"][name] = r
        print(name, r["verdict"], r["submitted"], r["reused"], flush=True)
        sink(report)

    session = Session(DELTA)
    for name, contract in [("initial","ch"), ("extend","all"), ("unchanged","all"),
                           ("only_traces","traces"), ("full_rebuild","all")]:
        if name == "full_rebuild":
            session = Session(DELTA)
        r = summarize(session.check({},["dm:20:"+contract]))
        report["matrix"][name] = r
        print(name, r["verdict"], r["submitted"], r["reused"], r["total_ms"], flush=True)
        sink(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--solver", nargs=2, help=argparse.SUPPRESS)
    cli.add_argument("--continue-methods", type=Path)
    cli.add_argument("--dafny", type=Path)
    args = cli.parse_args()
    if args.solver:
        name, method = args.solver
        if method not in ("z3","cvc5"):
            cli.error("unknown worker")
        if method == "cvc5":
            import cvc5.pythonic
        else:
            import z3
        text = dict(programs())[name]
        print(json.dumps(once(Program(text), text, method, None)))
        return
    if not args.out:
        cli.error("--out required")
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        def save(report):
            f.seek(0)
            f.write(json.dumps(report, indent=2)+"\n")
            f.truncate()
            f.flush()
        partial = json.loads(args.continue_methods.read_text()) if args.continue_methods else None
        experiments(args.dafny.resolve() if args.dafny else None, save, partial)


if __name__ == "__main__":
    main()
