"""Group reused C definitions by exact preprocessed bytes. Never reuse their proofs.

A group is labeled covered only if every separately verified occurrence is.
Unmatched or ambiguous definitions remain singletons.
"""

import json
import re
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from bench47 import digest, groups, identity, inputs
from bench_c import ROOT
from c_clang import compile_units
from c_llvm import DIVS, catalogue

DELIMS = re.compile(
    rb"""(?m)^[ \t]*\#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|[{};]"""
)
NAMES = re.compile(rb"([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")


def definitions(sources, names):
    candidates = defaultdict(set)
    for src in sources.values():
        code = re.sub(rb"(?m)^[ \t]*\#[ \t]*(?:line\s+)?\d+[^\n]*\n", b"", src.encode())
        previous = depth = 0
        header = b""
        for match in DELIMS.finditer(code):
            token = match[0]
            if token == b";" and depth == 0:
                previous = match.end()
            elif token == b"{":
                if not depth:
                    header = code[previous : match.start()]
                depth += 1
            elif token == b"}":
                depth -= 1
                if depth == 0:
                    found = names.intersection(x.decode() for x in NAMES.findall(header))
                    if len(found) == 1 and b"=" not in header:
                        h = sha256(code[previous : match.end()].strip()).hexdigest()
                        candidates[found.pop()].add(h)
                    previous = match.end()
        if depth:
            raise ValueError("unbalanced preprocessed source")
    return {name: next(iter(keys)) for name, keys in candidates.items() if len(keys) == 1}


def map_units(units, module, row):
    if module.rv47_digest != row["runs"]["A"]["linked_digest"]:
        raise ValueError("LLVM binding changed")
    fns, primary = catalogue([module], None, True)
    defs = definitions(units, {f.name for f in primary})
    out = []
    unmatched = 0
    ledger = iter(row["positions"])
    for f in fns:
        if f not in primary:
            continue
        body = sha256(re.sub(r"#\d+\b|!\d+\b", "@", str(f)).encode()).hexdigest()
        ordinal = 0
        for block in f.blocks:
            for v in block.instructions:
                if v.opcode not in DIVS:
                    continue
                ir, before, after, var = next(ledger)
                suffix = [ordinal, v.opcode, str(v.type)]
                if digest([body, *suffix]) != ir:
                    raise ValueError("LLVM ordinal changed")
                source = defs.get(f.name)
                if source is None:
                    unmatched += 1
                    source = digest([row["inputs"], len(out)])
                out.append([digest([source, *suffix]), before, after, var])
                ordinal += 1
    if next(ledger, None) is not None:
        raise ValueError("missing row")
    return {
        "group": row["group"],
        "task": row["task"],
        "inputs": row["inputs"],
        "unmatched": unmatched,
        "positions": out,
    }


def run(out):
    result = {}
    for suite in ("history", "numerical"):
        records = json.loads((ROOT / f"m47-{suite}.json").read_text(encoding="utf8"))["cases"]
        rows = []
        for r, (group, task, src, flags, dm, _, _) in zip(records, inputs(suite), strict=True):
            if r["inputs"] != identity(src) or (group, task) != (r["group"], r["task"]):
                raise ValueError("source changed")
            with compile_units(src, flags, dm, linked=True) as (units, modules, _):
                rows.append(map_units(units, modules[0], r))
        result[suite] = {"cases": rows, "summary": groups(rows)}
        print(suite, result[suite]["summary"], sum(r["unmatched"] for r in rows), flush=True)
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
