"""Cross-unit scaling on generated arithmetic, with real C files read by the CLI."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_c import DELTA, ROOT, cold
from bench_m42 import hashes


def project(size, depth):
    sources = {
        "model.h": """#include <stdint.h>
struct Config { uint32_t offset; uint16_t mode; };
extern unsigned nondet_uint(void);
"""
    }
    signature = "(const struct Config *cfg, const uint32_t *items)"
    header = ['#include "model.h"']
    calls = []
    for j in range(size):
        name = f"block{j}"
        decl = "uint32_t " + name + signature
        header.append(decl + ";")
        calls.append(f"    sum += {name}(&cfg, data);")
        lines = [
            '#include "model.h"',
            decl + " {",
            f"    uint32_t z = cfg->offset + items[{j % 4}] + {j}u;",
            "    uint32_t p = 1u, q = 1u;",
        ]
        for i in range(depth):
            lines += [
                f"    unsigned x{i}=nondet_uint(), y{i}=nondet_uint();",
                f"    p *= x{i} + y{i};",
                f"    q = q * x{i} + q * y{i};",
            ]
        lines += [
            "    uint32_t d = p - q + z*z + 1u;",
            f"    return items[{(j + 1) % 4}] / d;",
            "}",
        ]
        sources[name + ".c"] = "\n".join(lines) + "\n"
    sources["main.c"] = "\n".join(
        header
        + [
            "int main(void) {",
            "    struct Config cfg = {nondet_uint(), 1u};",
            "    uint32_t data[4] = {nondet_uint(),nondet_uint(),nondet_uint(),nondet_uint()};",
            "    uint32_t sum = 0u;",
            *calls,
            "    return sum != 0u;",
            "}",
            "",
        ]
    )
    return sources


def run(size, depth):
    sources = project(size, depth)
    out = {
        "size": size,
        "depth": depth,
        "files": len(sources),
        "hashes": hashes(sources),
        "lines": sum(len(s.splitlines()) for s in sources.values()),
        "results": {},
    }
    with TemporaryDirectory(dir=ROOT) as tmp:
        paths = []
        for name, code in sources.items():
            file = Path(tmp) / name
            file.write_text(code, encoding="utf-8", newline="\n")
            paths.append(str(file.relative_to(ROOT)))
        for mode, opts in [
            ("adaptive", []),
            ("exact", ["--exact"]),
            ("smt", ["--smt"]),
            ("previous_rules", ["--loops", "bounded", "--no-residues"]),
        ]:
            r = cold([sys.executable, "-B", "verify_c.py", *paths, *opts, "--delta", DELTA], mode)
            out["results"][mode] = r
            print(
                mode,
                r["verdict"],
                r["process_ms"],
                r.get("total_ms"),
                r.get("zero_routes"),
                r.get("reason"),
                flush=True,
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(64, 13), indent=2) + "\n", encoding="utf-8", newline="\n")
