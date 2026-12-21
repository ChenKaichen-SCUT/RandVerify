"""Offline M4.8 record audit. --replay also recompiles and checks every early certificate."""

import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction

from audit_m42 import check
from bench47 import SIZES, groups
from bench48 import DELTA, ORDERS, POSITIVE, SUITES, digest, examples, identity, totals
from bench_c import ROOT
from bench_rows48 import legacy_rows, scenarios
from bench_switch48 import BUDGET
from c47_check import difference_rows
from c48_index import inventory, model48
from c_clang import compile_units
from check48 import replay


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf8"))


def row_audit():
    data = read("m48-rows")
    for item, (n, label, nodes, rows) in zip(data, scenarios(), strict=True):
        check(
            (item["n"], item["case"], item["rows"], item["nodes"])
            == (n, label, len(rows), len(nodes)),
            "rows binding",
        )
        for key, method in (("legacy", legacy_rows), ("local", difference_rows)):
            stats = {}
            method(nodes, rows, stats)
            check({**stats, "ms": item[key]["ms"]} == item[key], "row checker work")
        local = item["local"]
        check(
            local["checked_rows"] == len(rows)
            and local.get("local_rows", 0) == int(label == "outlier"),
            "local coverage",
        )
        check(item["legacy"].get("full_expansion", 0) == int(label != "ordered"), "legacy switch")


def audit_case(c, prior):
    runs = c["runs"]
    cert = c["certificate"]
    proof = cert["proof"]
    decisions = c["decisions"]
    count = Counter(decisions)
    baseline = runs["ref"]["positive"]
    check(
        set(runs) == set(ORDERS) and len(decisions) == len(baseline) == c["count"],
        "position coverage",
    )
    check(set(count) <= POSITIVE | {"conditional", "unknown"}, "decision")
    check(sum(baseline) == runs["ref"]["certified"], "reference coverage")
    if prior:
        check(all(c[k] == prior[k] for k in ("inputs", "group", "task", "flags")), "M4.7 inputs")
        check(prior["runs"]["C"]["linked_digest"] == proof["ir"], "M4.7 bitcode")
        check([bool(x[2]) for x in prior["positions"]] == baseline, "M4.7 positions")
    flags = [x in POSITIVE for x in decisions]
    check(c["added"] == sum(x and not y for x, y in zip(flags, baseline, strict=True)), "gains")
    check(
        c["lost"] == sum(y and not x for x, y in zip(flags, baseline, strict=True)) == 0, "losses"
    )
    if prior:
        check(not c["added"], "unexpected coverage change")
    check(proof["world"] == c["world"] and cert["format"] == "rv48.1", "scope")
    q = Fraction()
    for arm, r in runs.items():
        check(r["inventory"] == runs["ref"]["inventory"], "compared sites")
        if arm == "ref":
            continue
        check(r["arm"] == ("C" if arm == "all" else arm) and r["accepted"], "arm")
        check(
            r["world"] == c["world"]
            and proof["ir"] == r["digest"]
            and digest(cert) == r["cert_hash"],
            "proof",
        )
        check(
            r["decisions"] == digest(decisions) and r["early_hash"] == runs["C"]["early_hash"],
            "paired decisions",
        )
        check(r["certified"] == sum(flags) and r["conditional"] == count["conditional"], "coverage")
        check(r["early"] == count["early"] and r["residual_proved"] == count["exact"], "early/late")
        check(
            r["residual_sites"] == r["modeled"] - (0 if arm == "all" else r["early"]),
            "residual size",
        )
        check(r["residual_sites"] or r["residual_nodes"] == 0, "empty residual")
        (attempt,) = r["attempts"]
        stats = attempt["checker"]
        n = stats["rows"]
        check(
            stats["accepted"] == r["early"]
            and n == stats.get("transfer_rows", 0) + stats.get("farkas_rows", 0),
            "row counts",
        )
        random = arm in ("B", "D") and n > 0
        if random:
            check(stats["projection_bits"] == 47, "fresh projection")
        else:
            check(stats.get("checked_rows", 0) == n, "exact check coverage")
        risk = Fraction(r["risk"])
        check(risk == (Fraction(1, 1 << 47) if random else 0) and risk <= DELTA, "risk")
        q += risk
    return q


def session_audit():
    runs = read("m48-session")
    original = next(c for c in read("m48-numerical")["cases"] if c["group"] == "libpng")
    start = runs["initial"]
    check(
        start["inputs"] == original["inputs"]
        and start["ir"] == original["certificate"]["proof"]["ir"]
        and start["trace"] == digest(original["decisions"]),
        "original libpng",
    )
    for x, y in (("initial", "unchanged"), ("edited", "cold_edited")):
        check(
            all(
                runs[x][k] == runs[y][k]
                for k in ("inputs", "flags", "ir", "trace", "sites", "certified", "early")
            ),
            "session equivalence",
        )
    for name, hits in (("initial", 0), ("unchanged", 15), ("edited", 14), ("cold_edited", 0)):
        r = runs[name]
        check(r["compiler"]["units"] == 15 and r["compiler"]["unit_hits"] == hits, "compiled units")
        check(r["compiler"]["native_hit"] == r["replay"] == (name == "unchanged"), "invalidate")
    check(
        runs["edited"]["ir"] != start["ir"] and runs["edited"]["early"] == 1 + start["early"],
        "new obligation",
    )


def run(recompile=False):
    adaptive = read("m48-switch")
    check(
        Fraction(adaptive["delta"]) == BUDGET and set(adaptive["suites"]) == set(SUITES),
        "adaptive suite",
    )
    extra = Fraction()
    sources = read("m47-sources")
    real = []
    sizes = {**SIZES, "dispatch": 3, "overlap": 5}
    pointer = Counter()
    open_groups = {}
    risk = Fraction()
    for name in SUITES:
        report = read("m48-" + name)
        cases = report["cases"]
        check(
            name == report["suite"]
            and len(cases) == sizes[name]
            and Fraction(report["delta"]) == DELTA,
            "suite",
        )
        check(totals(cases) == report["totals"], "totals")
        for c, f in zip(cases, adaptive["suites"][name], strict=True):
            r = c["runs"]["C"]
            check(
                all(f[k] == r[k] for k in ("digest", "cert_hash", "inventory", "decisions")),
                "adaptive pairing",
            )
            st = f["checker"]
            count = st.get("projected_rows", 0)
            check(
                st["rows"]
                == count + st.get("checked_rows", 0)
                == r["attempts"][0]["checker"]["rows"],
                "adaptive partition",
            )
            check(Fraction(f["risk"]) == (BUDGET if count else 0), "adaptive risk")
            check(
                0 <= f["projected_sites"] <= r["early"] and (count or not f["projected_sites"]),
                "adaptive attribution",
            )
            if count:
                check(
                    st["projection_bits"] == 52
                    and st.get("difference_steps", 0) + st.get("local_steps", 0)
                    >= st["projection_cost"],
                    "adaptive trigger",
                )
            extra += Fraction(f["risk"])
        old = read("m47-" + name)["cases"] if name in SIZES else [None] * sizes[name]
        pairs = examples(name) if recompile or name not in sources else [None] * sizes[name]
        for i, (c, prior, pair) in enumerate(zip(cases, old, pairs, strict=True)):
            risk += audit_case(c, prior)
            if name in sources:
                s = sources[name]["cases"][i]
                real.append(s)
                check(
                    s["inputs"] == c["inputs"]
                    and [bool(x[2]) for x in s["positions"]]
                    == [x in POSITIVE for x in c["decisions"]],
                    "source labels",
                )
            if name == "history":
                pointer.update(c["prior_pointer_sites"])
                check(
                    sum(c["prior_pointer_sites"].values()) == prior["formals"].get("escape", 0),
                    "escape cohort",
                )
            if name in ("controls", "dispatch", "matrix", "overlap"):
                # The deliberately modified operand must remain unproved.
                withheld = {
                    "open": [2],
                    "BAD_RECURSION": [1],
                    "BAD_RANGE": [0],
                    "BAD_SLOT": [3],
                    "ESCAPE": [1, 2],
                    "mutant": [0 if name == "matrix" else 32],
                }
                check(
                    [j for j, d in enumerate(c["decisions"]) if d not in POSITIVE]
                    == withheld.get(c["task"], []),
                    "fault or open entry",
                )
            if pair:
                group, task, src, flags, dm, world, _ = pair
                check(
                    (group, task, identity(src), flags, world)
                    == tuple(c[k] for k in ("group", "task", "inputs", "flags", "world")),
                    "source binding",
                )
            if recompile:
                with compile_units(src, flags, dm, modular=True, linked=True) as (_, ms, _):
                    res = replay(ms[0], c["certificate"], world)
                    check(
                        res["certificate_error_upper"] == "0"
                        and digest(res["sites"]) == c["runs"]["C"]["early_hash"],
                        "early evidence",
                    )
                    check(
                        [int(j) for j in res["sites"]]
                        == [j for j, d in enumerate(c["decisions"]) if d == "early"],
                        "early positions",
                    )
                    if name == "history" and c["prior_pointer_sites"]:
                        flow, trace, _ = inventory(ms[0], "indexed")
                        model, _ = model48(ms[0], flow, world, c["certificate"])
                        counter = Counter()
                        for t, (key, base, positive, _) in zip(trace, s["positions"], strict=True):
                            if base or type(t[-1]) is not int:
                                continue
                            arg = model.goals[model.sites[t[-1]]].parameter
                            if arg is None or not model.pending[arg][0].data46.get("address_taken"):
                                continue
                            reason = model.pointer_flags[model.labels[arg][0]]
                            check(not positive, "open component counted as proved")
                            counter[reason] += 1
                            open_groups.setdefault(reason, set()).add(key)
                        check(counter == c["prior_pointer_sites"], "recomputed pointer cohort")
        print(name, len(cases), "replayed" if recompile else "records checked", flush=True)
    check(read("m48-example") == read("m48-dispatch")["cases"][0]["certificate"], "demo")
    check(
        pointer
        == {"public-argument+returned-object-store": 110, "argument-store+unknown-input": 12},
        "open pointer components",
    )
    check(
        risk + extra
        <= sum(sizes.values()) * (Fraction(2, 1 << 47) + BUDGET)
        <= Fraction(1, 10**12),
        "joint risk",
    )
    row_audit()
    session_audit()
    if recompile:
        print("Open C groups", {k: len(v) for k, v in open_groups.items()})
    print("C groups", groups(real))
    print("Random checks", risk * (1 << 47), "+", extra / BUDGET, "joint error bound", risk + extra)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    run(p.parse_args().replay)
