"""Controlled C programs compiled to LLVM once for all modular proof configurations."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bench_c import ROOT
from bench_m42 import hashes
from c_clang import compile_units
from c_modular import modular_cover

FOLDER = ROOT / "examples" / "c" / "m46"


def fixture():
    return {n: (FOLDER / n).read_text(encoding="utf8") for n in ("modular.c", "loop.c")}


def family(n, broken=False):
    lines = [
        """extern unsigned input(void);
static unsigned rate(unsigned x,unsigned y){
    unsigned q=11u/(x+2u*y);
    (void)q;
    return 3u*x+6u*y;
}
unsigned stream(void) {
    unsigned l=0,r=0,s=0,t=0,out=0;
"""
    ]
    for j in range(n):
        lines.append("    t=input();")
        lines.append("    r+=t; s+=2u*t;" if j % 2 else "    l+=t; s+=t;")
        args = "l+l,r+r" if broken and j == n // 2 else "l,r"
        lines.append(f"    if(s) out+=19u/rate({args});")
    lines.extend(["    return out;", "}", ""])
    return {"stream.c": "\n".join(lines)}


def cases():
    for macro in (None, "BROKEN_LOOP", "BROKEN_STORE", "BROKEN_RATE"):
        yield "fixture", 0, macro or "", fixture()
    for n in (8, 64, 256, 512):
        yield "calls", n, "", family(n)
    yield "calls", 64, "doubled", family(64, True)


def run(path):
    report = {"cases": []}
    for i, (kind, n, fault, src) in enumerate(cases()):
        row = {"family": kind, "size": n, "fault": fault, "hashes": hashes(src), "results": {}}
        with compile_units(src, [fault] if fault and not n else (), modular=True) as (
            _,
            modules,
            meta,
        ):
            row["compiler"] = meta
            labels = ["exact", "auto", "random"]
            if kind == "fixture" and not fault:
                labels.append("no_induction")
            for label in labels if i % 2 else reversed(labels):
                result = modular_cover(
                    modules,
                    mode="exact" if label == "exact" else "adaptive",
                    batch="random" if label == "random" else "auto",
                    term_budget=2000000,
                    discovery="off" if label == "no_induction" else "auto",
                    explain=kind == "fixture",
                )
                row["results"][label] = result
                b = result["modular"]["batch"]
                print(
                    kind,
                    n,
                    fault,
                    label,
                    result["certified"],
                    result["sites"],
                    b.get("random_rows"),
                    result["modular"]["batch_ms"],
                    result["total_ms"],
                    flush=True,
                )
        report["cases"].append(row)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
