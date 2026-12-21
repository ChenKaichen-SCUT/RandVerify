"""Prefix and split-prefix arithmetic, one cold process per configuration."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_c import ROOT, cold
from bench_m42 import hashes
from c_clang import toolchain, version

EX = ROOT / "examples" / "c" / "m44"


def prefixes(n, fault=None):
    src = {k: (EX / k).read_text(encoding="utf-8") for k in ("charge.c", "charge.h")}
    lines = [
        '#include "charge.h"',
        "extern unsigned nondet_uint(void);",
        "int main(void){",
        "    unsigned s=0, left=0, right=0, x=0, total=0;",
    ]
    for j in range(n):
        part = "left" if j % 2 == 0 else "right"
        divisor = "s+s" if j == fault else "left+right"
        lines.extend(
            [
                "    x=nondet_uint();",
                "    s+=x;",
                f"    {part}+=3u*x;",
                f"    total+=charge(42u,s,{divisor});",
            ]
        )
    lines.extend(["    return total!=0u;", "}", ""])
    src["client.c"] = "\n".join(lines)
    return src


def run(path):
    report = {"family": "split prefix", "cases": []}
    for n, fault, frontend in [
        (8, None, "builtin"),
        (64, None, "builtin"),
        (256, None, "builtin"),
        (640, None, "builtin"),
        (640, None, "clang"),
        (64, 31, "builtin"),
    ]:
        src = prefixes(n, fault)
        if frontend == "clang":
            report["clang"] = version(tuple(toolchain()[0]))
        row = {
            "size": n,
            "fault": fault,
            "frontend": frontend,
            "hashes": hashes(src),
            "results": {},
        }
        with TemporaryDirectory(dir=ROOT) as tmp:
            files = []
            for name, text in src.items():
                p = Path(tmp) / name
                p.write_text(text, encoding="utf-8", newline="\n")
                files.append(str(p.relative_to(ROOT)))
            methods = {"auto": [], "exact": ["--exact"]}
            if n <= 64:
                methods["off"] = ["--batch", "off"]
            if fault is not None:
                methods["without_recenter"] = ["--no-recenter"]
            for label, params in methods.items():
                args = [
                    sys.executable,
                    "-B",
                    "verify_c.py",
                    *files,
                    "--frontend",
                    frontend,
                    "--term-budget",
                    "2000000",
                    "--timeout-ms",
                    "500",
                    *params,
                ]
                r = cold(args, label)
                row["results"][label] = r
                print(
                    n,
                    fault,
                    frontend,
                    label,
                    r["verdict"],
                    r.get("process_ms"),
                    r.get("total_ms"),
                    r.get("screen_ms"),
                    r.get("zero_routes"),
                    r.get("reason"),
                    flush=True,
                )
        report["cases"].append(row)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
