"""Cold C experiments. Synthetic stand-alone C functions only, no target execution."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
EX = ROOT / "examples" / "c"
DELTA = "1e-12"
Z3_MS = 2000
CBMC_SEC = 3
HEADER = "extern unsigned nondet_uint(void);\nextern int nondet_int(void);\n"


def series(n):
    """Linear source, product of n independent sums, two representations."""
    lines = [HEADER, "int main(void) {", "    unsigned guard=1u, divisor=1u;"]
    for i in range(n):
        lines.extend(
            [
                f"    unsigned a{i} = nondet_uint(), b{i} = nondet_uint();",
                f"    guard *= a{i} + b{i};",
                f"    divisor = divisor * a{i} + divisor * b{i};",
            ]
        )
    return "\n".join(lines + ["    if (!guard) return 0;", "    return 42u / divisor;", "}", ""])


def cases():
    def file(name):
        return (EX / name).read_text(encoding="utf-8")

    yield "unguarded", file("division.c"), [], "FAIL"
    yield "fixed", file("division.c"), ["FIXED"], "VALID"
    yield "rare", file("rare.c"), [], "FAIL"
    yield (
        "helper",
        file("contract.c")
        + "\n"
        + HEADER
        + """
int main(void) {
    unsigned a=nondet_uint(), x=nondet_uint(), y=nondet_uint(), z=nondet_uint();
    return compute(a,x,y,z) != 0u;
}
""",
        [],
        "VALID",
    )
    for label, expected, body in [
        ("wrap", "FAIL", "unsigned x=nondet_uint(); return 42u / (x+1u);"),
        ("stale_guard", "FAIL", "unsigned x=nondet_uint(); if (!x) return 0; x-=1u; return 6u/x;"),
        ("modulo", "FAIL", "int d=nondet_int(); int a=8; a %= d; return a;"),
        ("short_circuit", "VALID", "int d=nondet_int(); return !d || 42/d;"),
        ("ternary", "VALID", "int d=nondet_int(); return d ? 42%d : 0;"),
        ("odd", "VALID", "unsigned x=nondet_uint(); return 12u/(2u*x+1u);"),
        ("range", "VALID", "unsigned x=nondet_uint(); if (x<=7u) return 0; return 9u/(x-7u);"),
        (
            "constant_certificate",
            "VALID",
            "unsigned x=nondet_uint(); return 42u/((x+1u)*(x+1u)-x*x-2u*x+6u);",
        ),
        ("nonidentity", "FAIL", "unsigned x=nondet_uint(); return 42u / (x*(x-1u)-2u);"),
        ("loop", "FAIL", "int s=0; for(int i=0;i<5;i++) s += 4/(i-3); return s;"),
        (
            "signed_overflow",
            "UNKNOWN",
            "int d=nondet_int(); if (d==0) return 0; return (-2147483647-1)/d;",
        ),
        (
            "insufficient_unwind",
            "UNKNOWN",
            "unsigned n=nondet_uint(); while(n>0u) n--; return 1/(n+1u);",
        ),
    ]:
        yield label, HEADER + "int main(void) {\n    " + body + "\n}\n", [], expected
    yield "product", file("product.c"), [], "VALID"
    yield "product_bug", file("product.c"), ["MUTANT"], "FAIL"


def cbmc_command():
    if shutil.which("cbmc"):
        return ["cbmc"]
    if (ROOT.parent / "tools/cbmc-6.8.0/cbmc").is_file():
        cmd = ["../tools/cbmc-6.8.0/cbmc"]
        return ["wsl.exe", "-d", "Ubuntu", "--exec", *cmd] if sys.platform == "win32" else cmd
    return []


def cold(cmd, backend):
    start = perf_counter()
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=15, check=False)
    except subprocess.TimeoutExpired:
        return {
            "verdict": "UNKNOWN",
            "reason": "15 s external limit",
            "process_ms": round(1000 * (perf_counter() - start), 3),
        }
    ms = round(1000 * (perf_counter() - start), 3)
    if backend != "cbmc":
        out = json.loads(r.stdout)
        if r.returncode != {"FAIL": 1, "UNKNOWN": 2}.get(out["verdict"], 0):
            raise ValueError(r.stderr)
        return dict(out, process_ms=ms)
    if r.returncode in (124, 137):
        return {"verdict": "UNKNOWN", "reason": f"{CBMC_SEC} s process limit", "process_ms": ms}
    if r.returncode not in (0, 10):
        raise ValueError((r.stderr, r.stdout[-600:]))
    data = json.loads(r.stdout)
    props = [p for row in data for p in row.get("result", [])]
    failed = [p["property"] for p in props if p["status"] == "FAILURE"]
    if not props or (not failed and any(p["status"] != "SUCCESS" for p in props)):
        raise ValueError(data[-1])
    verdict = (
        "FAIL"
        if any(".division-by-zero." in p for p in failed)
        else "UNKNOWN"
        if failed
        else "VALID"
    )
    return {"verdict": verdict, "failed": failed, "checks": len(props), "process_ms": ms}


def measure(name, source, defines, expected, methods, cbmc):
    row = {
        "case": name,
        "expected": expected,
        "defines": defines,
        "lines": len(source.splitlines()),
        "sha256": sha256(source.encode()).hexdigest(),
        "results": {},
    }
    with TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder) / "sample.c"
        path.write_text(source, encoding="utf-8", newline="\n")
        file = path.relative_to(ROOT).as_posix()
        flags = ["-D" + x for x in defines]
        for method in methods:
            if method == "cbmc":
                if not cbmc:
                    continue
                prefix = ["timeout", "-k", "1s", f"{CBMC_SEC}s"]
                if cbmc[0] == "wsl.exe":
                    base = cbmc[:-1] + prefix + cbmc[-1:]
                elif shutil.which("timeout") and sys.platform != "win32":
                    base = prefix + cbmc
                else:
                    base = cbmc
                cmd = [
                    *base,
                    file,
                    *flags,
                    "--div-by-zero-check",
                    "--signed-overflow-check",
                    "--unwind",
                    "9",
                    "--unwinding-assertions",
                    "--json-ui",
                ]
            else:
                mode = [] if method == "adaptive" else ["--" + method]
                cmd = [
                    sys.executable,
                    "-B",
                    "verify_c.py",
                    file,
                    *flags,
                    *mode,
                    "--delta",
                    DELTA,
                    "--timeout-ms",
                    str(Z3_MS),
                    "--unwind",
                    "8",
                    "--loops",
                    "bounded",
                    "--no-residues",
                ]
            row["results"][method] = cold(cmd, method)
    print(name, [(k, v["verdict"], v["process_ms"]) for k, v in row["results"].items()], flush=True)
    return row


def suite():
    cbmc = cbmc_command()
    cbmc_version = (
        subprocess.check_output(cbmc + ["--version"], cwd=ROOT, text=True).strip() if cbmc else None
    )
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "z3": version("z3-solver"),
        "pycparser": version("pycparser"),
        "cbmc": cbmc_version,
        "cbmc_command": cbmc,
        "z3_ms": Z3_MS,
        "cbmc_seconds": CBMC_SEC,
        "delta_per_call": DELTA,
    }
    result["cases"] = [measure(*case, ["adaptive", "cbmc"], cbmc) for case in cases()]
    result["series"] = []
    for n in (2, 8, 14, 64, 512):
        methods = ["adaptive", "exact", "smt", "cbmc"] if n <= 14 else ["adaptive"]
        result["series"].append(measure(f"product_{n}", series(n), [], "VALID", methods, cbmc))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    opts.out.write_text(json.dumps(suite(), indent=2) + "\n", encoding="utf-8", newline="\n")
