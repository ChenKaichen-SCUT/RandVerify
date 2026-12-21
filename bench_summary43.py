"""One cold process per strategy, on the same repeated scalar leaf."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_c import ROOT, cold
from bench_m42 import hashes


def repeated(calls, depth):
    names = ["z"] + [f"{p}{i}" for i in range(depth) for p in ("x", "y")]
    signature = "unsigned fee(" + ", ".join("unsigned " + s for s in names) + ")"
    header = '#include "fee.h"'
    body = [header, signature + " {", "    unsigned p=1u, q=1u;"]
    for i in range(depth):
        body.extend([f"    p *= x{i}+y{i};", f"    q = q*x{i} + q*y{i};"])
    body.extend(["    return 42u / (p-q+z*z+1u);", "}", ""])
    main = [
        header,
        "extern unsigned nondet_uint(void);",
        "int main(void) {",
        "    unsigned total=0u;",
    ]
    for j in range(calls):
        actuals = ", ".join(["nondet_uint()"] * len(names))
        main.append(f"    total += fee({actuals});")
    main.extend(["    return total!=0u;", "}", ""])
    return {"fee.h": signature + ";\n", "fee.c": "\n".join(body), "client.c": "\n".join(main)}


def run(calls=64, depth=13):
    src = repeated(calls, depth)
    out = {"calls": calls, "depth": depth, "hashes": hashes(src), "results": {}}
    with TemporaryDirectory(dir=ROOT) as folder:
        paths = []
        for k, v in src.items():
            p = Path(folder) / k
            p.write_text(v, encoding="utf-8", newline="\n")
            paths.append(str(p.relative_to(ROOT)))
        for key, args in [
            ("adaptive", []),
            ("exact", ["--exact"]),
            ("inline", ["--no-summaries"]),
            ("inline_exact", ["--no-summaries", "--exact"]),
        ]:
            row = cold(
                [sys.executable, "-B", "verify_c.py", *paths, "--frontend", "clang", *args], key
            )
            out["results"][key] = row
            print(
                key, row["verdict"], row.get("process_ms"), row.get("engine_ms"), row.get("reason")
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.parse_args().out.write_text(
        json.dumps(run(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
