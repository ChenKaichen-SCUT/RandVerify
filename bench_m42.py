"""One cold process per configuration. C inputs are parsed only."""

import argparse
import json
import platform
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_c import CBMC_SEC, DELTA, ROOT, Z3_MS, cbmc_command, cold, series

SAMPLES = ROOT / "examples" / "c" / "m42"


def snapshot(*names):
    return {name: (SAMPLES / name).read_text(encoding="utf-8") for name in names}


def cases():
    project = snapshot("request.c", "score.c", "rates.h")
    yield "project", project, "estimate", [], "safe", 8
    yield "project_fault", project, "estimate", ["BROKEN"], "error", 8
    yield "index", project, "estimate", ["MISSING_BOUNDS"], "unknown", 8
    for name in ["stream", "quadratic"]:
        src = snapshot(name + ".c")
        yield name, src, "main", [], "safe", 8
        yield name + "_fault", src, "main", ["BROKEN"], "error", 8
    for n in [14, 256]:
        code = (
            series(n)
            .replace("    if (!guard) return 0;", "    unsigned x=nondet_uint();")
            .replace("42u / divisor", "42u / (guard-divisor+x*x+1u)")
        )
        yield f"hidden_{n}", {"hidden.c": code}, "main", [], "safe", 8
    loop = snapshot("stream.c")["stream.c"].replace("i < 5u", "i < 14u")
    yield "stream_14", {"stream.c": loop}, "main", [], "safe", 14
    for label, code, expected in [
        ("conditional", "if ((x&3u)!=2u) return 0; return 42u/x;", "safe"),
        ("square", "return 42u/(x*x+1u);", "safe"),
        ("square_fault", "return 42u/(x*x-1u);", "error"),
        ("countdown", "while(x>0u) x--; return 1u/(x+1u);", "safe"),
        ("narrow_fault", "uint8_t y=x; if (x==0u) return 0; return 42u/y;", "error"),
    ]:
        yield (
            label,
            {
                "scalar.c": "#include <stdint.h>\nextern unsigned nondet_uint(void);\nint main(void) {\n    unsigned x=nondet_uint();\n    "
                + code
                + "\n}\n"
            },
            "main",
            [],
            expected,
            8,
        )


def hashes(src):
    return {key: sha256(text.encode()).hexdigest() for key, text in src.items()}


def measure(cbmc, label, src, entry, defines, expected, unwind):
    methods = {"adaptive": []}
    if label != "hidden_256":
        methods["exact"] = ["--exact"]
        if label in ("project", "stream", "countdown"):
            methods["bounded"] = ["--loops", "bounded"]
        if label in ("hidden_14", "stream_14", "square", "conditional"):
            methods["smt"] = ["--smt"]
        if cbmc and label != "stream_14":
            methods["cbmc"] = []
    opts = ["-D" + x for x in defines]
    results = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        paths = []
        for name, source in src.items():
            file = folder / name
            file.write_text(source, encoding="utf-8", newline="\n")
            paths.append(file.relative_to(ROOT).as_posix())
        for method, switches in methods.items():
            if method == "cbmc":
                timer = ["timeout", "-k", "1s", f"{CBMC_SEC}s"]
                if cbmc[0] == "wsl.exe":
                    cmd = cbmc[:-1] + timer + cbmc[-1:]
                elif sys.platform != "win32":
                    cmd = timer + cbmc
                else:
                    cmd = cbmc
                cmd += [k for k in paths if k.endswith(".c")] + opts
                cmd += [
                    "--function",
                    entry,
                    "--unwind",
                    str(unwind + 1),
                    "--unwinding-assertions",
                    "--div-by-zero-check",
                    "--signed-overflow-check",
                    "--bounds-check",
                    "--json-ui",
                ]
            else:
                cmd = [
                    sys.executable,
                    "-B",
                    "verify_c.py",
                    *paths,
                    *opts,
                    *switches,
                    "--entry",
                    entry,
                    "--unwind",
                    str(unwind),
                    "--delta",
                    DELTA,
                    "--timeout-ms",
                    str(Z3_MS),
                ]
            results[method] = cold(cmd, method)
    print(label, [(m, r["verdict"], r["process_ms"]) for m, r in results.items()], flush=True)
    return {
        "case": label,
        "entry": entry,
        "sources": hashes(src),
        "defines": defines,
        "expected": expected,
        "unwind": unwind,
        "results": results,
    }


def suite():
    cbmc = cbmc_command()
    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "z3": version("z3-solver"),
        "pycparser": version("pycparser"),
        "cbmc": cbmc,
        "delta_per_run": DELTA,
        "cbmc_limit_s": CBMC_SEC,
        "z3_query_ms": Z3_MS,
    }
    return {"meta": meta, "cases": [measure(cbmc, *case) for case in cases()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    opts.out.write_text(json.dumps(suite(), indent=2) + "\n", encoding="utf-8", newline="\n")
