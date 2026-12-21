"""Aggregate proof needs on the frozen M4.4 population. No search for failing inputs."""

import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from bench_c import ROOT
from bench_flow44 import PER_RUN
from c_batch import cone, context
from c_clang import compile_units
from c_flow import Flow, literal
from c_llvm import certify, ingest
from svcomp43 import COMMIT, GROUPS, tasks


def cyclic(frame, start, cache):
    """A phi in a CFG cycle may need an inductive fact. This is an overestimate."""
    if start not in cache:
        seen = set()
        todo = [p for p, _, _ in frame.preds[start]]
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur == start:
                break
            todo.extend(p for p, _, _ in frame.preds[cur])
        cache[start] = start in seen
    return cache[start]


def classify(frame, v, cache):
    if v in frame.args:
        return "parameter", []
    inst = frame.defs.get(v)
    if inst is None:
        return "opaque", []
    op = inst.opcode
    if op == "load":
        return "memory", []
    if op in ("call", "invoke", "callbr"):
        return "return", []
    args = list(inst.operands)
    if op == "phi":
        return ("cyclic-phi" if cyclic(frame, inst.block, cache) else "join"), args
    if op == "select":
        return "join", args[1:]
    if op in ("sext", "zext"):
        return "extension", args
    if op in ("add", "sub") or (op == "mul" and any(literal(x) is not None for x in args)):
        return "affine", args
    return "range-or-bits", args


def describe(site, g, c, direct, cache):
    f, v, _ = site
    primary = classify(f, f.plain(v), cache)[0]
    tags = set()
    todo = [v]
    seen = set()
    while todo and len(seen) < 256:
        x = todo.pop()
        if x in seen or literal(x) is not None:
            continue
        seen.add(x)
        label, args = classify(f, x, cache)
        tags.add(label)
        todo.extend(args)
    if todo:
        tags.add("capped")
    graph = cone(g, [c.b])
    leaves = {i for i, edges in graph.items() if not edges and g.literal(i) is None}
    if len(leaves) >= 2:
        tags.add("multiple-word-atoms")
    guards, _ = context(g, c.path)
    if any(g.literal(h) is None for h in guards):
        tags.add("has-local-guard")
        if len(leaves) >= 2:
            tags.add("multiple-with-guard")
    if direct:
        tags.add("direct-only")
    return "caller-set" if direct else primary, tags


def census(modules):
    trace = []
    flow = Flow()
    data = ingest(modules, flow, True, trace)
    g = data[0]
    ids = [t[-1] for t in trace]
    extra = flow.certificates(True)
    r = certify(data, PER_RUN, extra=extra, batch="auto", trace=trace)
    top, features, cache = Counter(), Counter(), {}
    for i, t in zip(ids, trace, strict=True):
        route = t[-1]
        if route == "unmodeled":
            top["unmodeled"] += 1
        elif route == "unresolved" or route.startswith("direct-"):
            key, tags = describe(flow.sites[i], g, g.checks[i], route.startswith("direct-"), cache)
            top[key] += 1
            features.update(tags)
    if sum(top.values()) != r["uncertified"] or top["caller-set"] != r["direct_only_extra"]:
        raise ValueError("unclassified population")
    return {
        "trace_hash": sha256(json.dumps(trace).encode()).hexdigest(),
        "primary": dict(top),
        "features": dict(features),
        "sites": r["sites"],
        "missing": r["uncertified"],
        "certified": r["certified"],
        "variable": r["variable_sites"],
        "verdict": r["verdict"],
        "random_attempted": r["random_attempted"],
        "batch_jobs": r["affine_batch"]["goals"],
        "eligible": r["affine_batch"].get("eligible_goals", 0),
        "pruned_pairs": r["affine_batch"].get("pruned_pairs", 0),
        "sparse_work": r["affine_batch"].get("exact_work", 0),
    }


def aggregate(rows):
    out = Counter()
    for row in rows:
        out.update(
            {
                k: row[k]
                for k in (
                    "missing",
                    "sites",
                    "certified",
                    "variable",
                    "random_attempted",
                    "batch_jobs",
                    "eligible",
                    "pruned_pairs",
                    "sparse_work",
                )
            }
        )
    return dict(
        out,
        tasks=len(rows),
        **{
            k: dict(sum((Counter(row[k]) for row in rows), Counter()))
            for k in ("primary", "features")
        },
    )


def run(path):
    reference = json.loads((ROOT / "m44-flow.json").read_text(encoding="utf-8"))
    old = {(r["group"], r["task"]): r for r in reference["cases"]}
    rows = []
    out = {"commit": COMMIT, "cases": rows, "groups": {}}
    for group in GROUPS[1:]:
        batch = []
        for meta, src in tasks(group):
            previous = old[group, meta["task"]]
            if any(meta[k] != previous[k] for k in ("sha256", "task_sha256", "data_model")):
                raise ValueError("input changed")
            with compile_units({meta["src"]: src}, data_model=meta["data_model"]) as (
                _,
                modules,
                _,
            ):
                r = census(modules)
            if r["trace_hash"] != previous["indexed"]["trace_hash"]:
                raise ValueError("different arithmetic proof decisions")
            batch.append(
                dict(r, **{k: meta[k] for k in ("group", "task", "sha256", "task_sha256")})
            )
        rows.extend(batch)
        out["groups"][group] = aggregate(batch)
        out["total"] = aggregate(rows)
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(group, out["groups"][group], flush=True)
    if len(rows) != 40 or out["total"]["missing"] != 723:
        raise ValueError("expected all 40 paired inputs")
    print("Total", out["total"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
