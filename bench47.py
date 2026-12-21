"""One measurement per arm on identical LLVM bitcode, with position-level pairing."""

import ctypes
import gc
import json
import re
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from bench_c import ROOT
from bench_modular46 import digest
from c47 import ARMS, certified_cover, solve
from c47_ir import Model
from c_clang import compile_units
from cases47 import family, fixture, matrix
from numerical47 import ARCHIVES, project
from svcomp43 import GROUPS, tasks


def rss_kib():
    # Process resident bytes at boundaries. Not a per-method allocation count.
    if sys.platform == "win32":
        words = (ctypes.c_size_t * 10)()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(words), ctypes.sizeof(words)
        )
        if ok and ctypes.sizeof(ctypes.c_size_t) == 8:
            return words[2] // 1024
    if sys.platform.startswith("linux"):
        text = Path("/proc/self/status").read_text()
        return int(re.search(r"VmRSS:\s*(\d+)", text)[1])
    return None


def inputs(suite):
    if suite == "history":
        for group in GROUPS[1:]:
            for meta, src in tasks(group):
                yield group, meta["task"], {meta["src"]: src}, [], meta["data_model"], "open", meta
    elif suite == "numerical":
        for key in ARCHIVES:
            src, flags = project(key)
            yield key, "library", src, flags, "LP64", "open", {"archive": ARCHIVES[key][-1]}
    elif suite == "matrix":
        for width in (4, 16, 32, 64):
            yield "matrix", str(width), matrix(12, width), [], "LP64", "open", {}
        yield "matrix", "mutant", matrix(12, 16, True), [], "LP64", "open", {}
    else:
        for world, flag in [
            ("open", ""),
            ("executable", ""),
            ("executable", "BAD_RECURSION"),
            ("executable", "BAD_RANGE"),
        ]:
            yield "fixture", flag or world, fixture(), [flag] if flag else [], "LP64", world, {}
        for n in (16, 64, 256, 512, 1024):
            yield "prefix", str(n), family(n), [], "LP64", "open", {}
        yield "prefix", "mutant", family(64, True), [], "LP64", "open", {}


SIZES = {"history": 40, "numerical": len(ARCHIVES), "controls": 10, "matrix": 5}
# Freeze the historical request. Every random check rounds to 47 bits.
# Even with the supplementary matrix cases 120 * 2^-47 < 10^-12.
BUDGET = Fraction(1, 110 * 10**12)


def identity(src):
    return digest([(k, sha256(v.encode()).hexdigest()) for k, v in src.items()])


def positions(m, trace, remaining, extra, claims):
    # A grouping key, not a proof cache. Retain function names and literals.
    # Ignore LLVM attribute and metadata index renumbering across units.
    functions = list(m.flow.catalog)
    body = {}
    ids = iter(m.sites)
    out = []
    for number, ordinal, op, bits, route in trace:
        if number not in body:
            text = re.sub(r"#\d+\b|!\d+\b", "@", str(functions[number]))
            body[number] = sha256(text.encode()).hexdigest()
        eligible = route not in ("literal", "literal-arms", "unmodeled")
        i = next(ids) if eligible else None
        old = (i not in remaining or i in extra) if eligible else route != "unmodeled"
        new = old or i in claims
        key = digest([body[number], ordinal, op, bits])
        out.append([key, int(old), int(new), int(route != "literal")])
    if next(ids, None) is not None:
        raise ValueError("position mismatch")
    return out


def record(ms, arm, world, shared):
    row = {}
    samples = {"start": rss_kib()}

    def observe(m, tr, remaining, extra, cond, claims, added, cert):
        row.update(
            trace=digest(tr),
            partition=digest([(k, extra.get(k), cond.get(k)) for k in remaining]),
            sites_hash=digest(sorted(added.items())),
            claims_hash=digest(sorted(claims.items())),
            cert_hash=digest(cert),
            certificate_bytes=len(json.dumps(cert, separators=(",", ":")).encode()),
        )
        if arm != "A":
            return
        shared["positions"] = positions(m, tr, remaining, extra, claims)
        formal = {
            i: m.goals[m.sites[i]].parameter
            for i in remaining
            if i not in extra and m.goals[m.sites[i]].parameter is not None
        }
        shared["formals"] = dict(Counter(m.status[p] for p in formal.values()))
        shared["formal_new"] = sum(i in claims for i in formal)
        shared["old_conditional"] = len(cond)
        if world == "open" and not m.stats["assembly"] and "main" in m.component:
            # A scope sensitivity study outside the timing region; never count
            # these conditional conclusions towards open-library coverage.
            alt = Model(ms[0], m.flow, "executable")
            info, accepted, _, _ = solve(alt, "A", BUDGET)
            if not info["accepted"]:
                raise ValueError("conditional replay rejected")
            shared["scope_study"] = {
                "eligible_external": sum(
                    alt.status[alt.goals[alt.sites[i]].parameter] == "executable" for i in formal
                ),
                "new_formal": sum(i in accepted and i not in claims for i in formal),
                "new_sites": sum(
                    i not in extra and i not in claims and i in accepted for i in remaining
                ),
                "former_conditional": sum(i in accepted and i not in claims for i in cond),
            }

    result = certified_cover(
        ms,
        arm=arm,
        world=world,
        delta=BUDGET,
        observer=observe,
        sample=lambda key: samples.update({key: rss_kib()}),
    )
    info = result["certificates"]
    row.update(info)
    row.update(
        sites=result["sites"],
        variable=result["variable_sites"],
        certified=result["certified"],
        conditional=result["direct_only_extra"],
        random_new=result["random_certified"],
        engine_ms=result["total_ms"],
        rss_kib=samples,
    )
    return row


def totals(rows):
    out = {}
    for arm in ARMS:
        agg = Counter()
        for item in rows:
            r = item["runs"][arm]
            for key in (
                "baseline_ms",
                "model_ms",
                "propagate_ms",
                "search_ms",
                "verify_ms",
                "engine_ms",
                "sites",
                "variable",
                "certified",
                "conditional",
                "baseline",
                "added",
                "projected_sites",
                "random_new",
            ):
                agg[key] += r[key]
            agg["compile_ms"] += item["compiler"]["compile_ms"]
            agg["native_ms"] += item["compiler"]["native_ms"]
            agg["discovery_ms"] += r["propagate_ms"] + r["search_ms"]
            agg["end_ms"] += r["engine_ms"] + item["compiler"]["compile_ms"]
            for group, keys in (
                ("analysis", ["summary_cells", "cone_entries"]),
                ("checker", ["rows", "call_edges", "farkas_rows", "transfer_rows"]),
                (
                    "model",
                    [
                        "nodes",
                        "goals",
                        "complete",
                        "recursive_scc",
                        "indirect",
                        "return_instantiations",
                    ],
                ),
            ):
                for key in keys:
                    agg[key] += r[group].get(key, 0)
        out[arm] = {k: round(v, 4) for k, v in agg.items()}
    return out


def groups(rows):
    unique = defaultdict(set)
    for r in rows:
        for k, old, new, variable in r["positions"]:
            unique[k].add((old, new, variable))
    return {
        "unique": len(unique),
        "unique_variable": sum(any(v for _, _, v in s) for s in unique.values()),
        "prior_all_contexts": sum(all(o for o, _, _ in s) for s in unique.values()),
        "now_all_contexts": sum(all(n for _, n, _ in s) for s in unique.values()),
        "mixed": sum(len(s) > 1 for s in unique.values()),
    }


def run(suite, out):
    ref = json.loads((ROOT / "m46-software.json").read_text(encoding="utf8"))
    old = {(x["group"], x["task"]): x for x in ref["cases"]}
    rows = []
    report = {"suite": suite, "per_check": str(BUDGET), "cases": rows}
    # Import before timing and rotate the four arms. No warm-up executions.
    from importlib import import_module

    import_module("c47_propose")
    for i, (group, task, src, flags, dm, world, meta) in enumerate(inputs(suite)):
        item = {
            "group": group,
            "task": task,
            "inputs": identity(src),
            "flags": flags,
            "meta": meta,
            "runs": {},
        }
        with compile_units(src, flags, dm, modular=True, linked=True) as (_, ms, compiler):
            item["compiler"] = compiler
            for arm in ("ABDC", "BCAD", "CDBA", "DACB")[i % 4]:
                gc.collect()
                r = item["runs"][arm] = record(ms, arm, world, item)
                if not r["accepted"]:
                    raise ValueError(r["reason"])
                if suite == "history":
                    o = old[group, task]
                    if any(meta[k] != o[k] for k in ("sha256", "task_sha256")) or (
                        r["trace"] != o["exact"]["prior_trace"]
                        or r["partition"] != o["exact"]["partition"]
                        or r["baseline"] != o["exact"]["certified"]
                    ):
                        raise ValueError("different M4.6 population")
        item["same"] = all(
            len({r[k] for r in item["runs"].values()}) == 1
            for k in (
                "linked_digest",
                "trace",
                "partition",
                "sites_hash",
                "claims_hash",
                "cert_hash",
            )
        )
        rows.append(item)
        print(group, task, r["baseline"], r["added"], r["sites"], item["same"], flush=True)
    if len(rows) != SIZES[suite]:
        raise ValueError("missing cases")
    report["totals"] = totals(rows)
    if suite in ("history", "numerical"):
        report["dedup"] = groups(rows)
    out.write_text(
        json.dumps(report, ensure_ascii=True, separators=(",", ":")) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=list(SIZES))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.suite, args.out)
