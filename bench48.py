"""Paired comparison on identical bitcode. Each distinct pipeline runs once."""

import gc
import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

from bench47 import digest, identity, inputs
from bench_c import ROOT
from c47 import certified_cover
from c48 import structured_cover
from c_clang import compile_units
from check48 import replay

SUITES = ("history", "numerical", "controls", "matrix", "dispatch", "overlap")
ORDERS = ("ref", "A", "B", "C", "D", "E", "all")
DELTA = Fraction(1, 126 * 10**12)
POSITIVE = {"literal", "literal-arms", "early", "exact"}


def examples(suite):
    if suite == "overlap":
        from overlap48 import overlap

        for n in (64, 128, 256, 512):
            yield "cuts", str(n), overlap(n), [], "LP64", "open", {}
        yield "cuts", "mutant", overlap(128, True), [], "LP64", "open", {}
        return
    if suite != "dispatch":
        yield from inputs(suite)
        return
    s = (ROOT / "examples/c/m48/dispatch.c").read_text(encoding="utf8")
    for flag in ("", "BAD_SLOT", "ESCAPE"):
        yield (
            "dispatch",
            flag or "normal",
            {"dispatch.c": s},
            [flag] if flag else [],
            "LP64",
            "open",
            {},
        )


def reference(ms, world, record):
    seen = {}

    def observe(m, tr, remain, extra, cond, claims, added, cert):
        ids = iter(m.sites)
        ledger = []
        flags = []
        for n, j, op, ty, route in tr:
            flags.append((n, j, op, ty))
            if route in ("literal", "literal-arms", "unmodeled"):
                ledger.append(route != "unmodeled")
            else:
                i = next(ids)
                ledger.append(i not in remain or i in extra or i in claims)
        if next(ids, None) is not None:
            raise ValueError("incomplete reference")
        seen.update(ledger=ledger, inventory=digest(flags))

    d = certified_cover(ms, world=world, arm="C", delta=DELTA, observer=observe)
    if not d["certificates"]["accepted"] or sum(seen["ledger"]) != d["certified"]:
        raise ValueError("reference rejected or miscounted")
    if record and (
        seen["ledger"] != [bool(x[2]) for x in record["positions"]]
        or d["certificates"]["linked_digest"] != record["runs"]["C"]["linked_digest"]
    ):
        raise ValueError("M4.7 bitcode or evidence mismatch")
    return {
        "certified": d["certified"],
        "engine_ms": d["total_ms"],
        "baseline_ms": d["certificates"]["baseline_ms"],
        "inventory": seen["inventory"],
        "positive": seen["ledger"],
    }


def measure(ms, world, arm, old, item):
    aux = {}

    def inspect(m, tr, labels, cert, claims):
        aux["positive"] = [x in POSITIVE for x in labels]
        aux["decisions"] = digest(labels)
        aux["inventory"] = digest([list(t[:4]) for t in tr])
        aux["cert_hash"] = digest(cert)
        aux["early_hash"] = digest(
            {str(j): claims[key] for j, (*_, key) in enumerate(tr) if key in claims}
        )
        if arm != "C":
            return
        item["certificate"] = cert
        item["decisions"] = labels
        pointer = Counter()
        if old:
            for t, (_, baseline, _, _) in zip(tr, old["positions"], strict=True):
                if baseline or type(t[-1]) is not int:
                    continue
                p = m.goals[m.sites[t[-1]]].parameter
                if p is not None and m.pending[p][0].data46.get("address_taken"):
                    pointer[m.pointer_flags.get(m.labels[p][0], "untracked")] += 1
        item["prior_pointer_sites"] = dict(pointer)

    d = structured_cover(
        ms,
        arm="C" if arm == "all" else arm,
        delta=DELTA,
        world=world,
        observer=inspect,
        solve_all=arm == "all",
    )
    r = d["structured"]
    if not r["accepted"] or sum(aux["positive"]) != d["certified"]:
        raise ValueError("producer rejected or miscounted")
    return {
        **aux,
        "certified": d["certified"],
        "conditional": d["direct_only_extra"],
        "risk": d["certificate_error_upper"],
        "engine_ms": d["total_ms"],
        **r,
    }


def totals(cases):
    results = {}
    for arm in ORDERS:
        t = Counter()
        for c in cases:
            d = c["runs"][arm]
            t["compile_ms"] += c["compiler"]["compile_ms"]
            t["end_ms"] += c["compiler"]["compile_ms"] + d["engine_ms"]
            for k in (
                "certified",
                "engine_ms",
                "index_ms",
                "model_ms",
                "residual_ms",
                "residual_nodes",
                "residual_sites",
                "residual_proved",
                "modeled",
                "early",
                "conditional",
            ):
                t[k] += d.get(k, 0)
            if arm == "ref":
                continue
            for a in d["attempts"]:
                t["discovery_ms"] += a.get("propagate_ms", 0) + a.get("search_ms", 0)
                t["verify_ms"] += a.get("verify_ms", 0)
                t["retries"] += int("rejected" in a)
                for key in (
                    "fallback_rows",
                    "local_rows",
                    "fragment_hits",
                    "rows",
                    "checked_rows",
                    "split_rows",
                ):
                    t[key] += a.get("checker", {}).get(key, 0)
            for k in (
                "indirect",
                "resolved_indirect",
                "target_edges",
                "formal_pointer",
                "complete",
            ):
                t[k] += d["model"].get(k, 0)
        results[arm] = {k: round(v, 4) for k, v in t.items()}
    return results


def run(suite, path):
    report = {"suite": suite, "delta": str(DELTA), "cases": []}
    prior = (
        json.loads((ROOT / f"m47-{suite}.json").read_text(encoding="utf8"))["cases"]
        if suite not in ("dispatch", "overlap")
        else None
    )
    for index, (group, task, src, flags, dm, world, _) in enumerate(examples(suite)):
        old = prior[index] if prior else None
        item = {
            "group": group,
            "task": task,
            "inputs": identity(src),
            "flags": flags,
            "world": world,
            "runs": {},
        }
        if old and any(old[k] != item[k] for k in ("group", "task", "inputs", "flags")):
            raise ValueError("input pairing")
        runs = item["runs"]
        with compile_units(src, flags, dm, modular=True, linked=True) as (_, ms, meta):
            item["compiler"] = meta
            k = index % len(ORDERS)
            for arm in ORDERS[k:] + ORDERS[:k]:
                gc.collect()
                runs[arm] = (
                    reference(ms, world, old)
                    if arm == "ref"
                    else measure(ms, world, arm, old, item)
                )
            # Outside timing, validate every distinct published proof with fresh
            # typed frames. All five arms must have submitted the same proof.
            row = runs["C"]
            if any(r["inventory"] != row["inventory"] for r in runs.values()):
                raise ValueError("site index mismatch")
            if any(
                any(r[key] != row[key] for key in ("cert_hash", "early_hash", "decisions"))
                for a, r in runs.items()
                if a != "ref"
            ):
                raise ValueError(f"arm disagreement {group} {task}")
            standalone = replay(ms[0], item["certificate"], world)
            if digest(standalone["sites"]) != row["early_hash"]:
                raise ValueError("standalone mismatch")
        early = row["positive"]
        baseline = runs["ref"]["positive"]
        item["count"] = len(early)
        item["added"] = sum(x and not y for x, y in zip(early, baseline, strict=True))
        item["lost"] = sum(y and not x for x, y in zip(early, baseline, strict=True))
        for arm, r in runs.items():
            if arm != "ref":
                del r["positive"]
        report["cases"].append(item)
        print(group, task, item["count"], sum(early), item["added"], item["lost"], flush=True)
    report["totals"] = totals(report["cases"])
    path.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.suite, args.out)
