"""Positive proof coverage, frozen M4.5 cohorts, one SSA compilation per task."""

import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from bench_c import ROOT
from bench_evidence45 import describe
from c_clang import compile_units
from c_modular import modular_cover
from svcomp43 import COMMIT, GROUPS, tasks


def digest(x):
    return sha256(json.dumps(x).encode()).hexdigest()


def measure(modules, mode, delta):
    row = {}

    def observe(trace, remaining, extra, conditional, flow, g):
        row["prior_trace"] = digest(trace)
        row["partition"] = digest([(k, extra.get(k), conditional.get(k)) for k in remaining])
        cohorts = {}
        widths = {}
        cache = {}
        for i, route in remaining.items():
            label, _ = describe(flow.sites[i], g, g.checks[i], route.startswith("direct-"), cache)
            key = "proved" if i in extra else "conditional" if i in conditional else "unresolved"
            cohorts.setdefault(label, Counter())[key] += 1
            widths.setdefault(label, Counter())[str(flow.sites[i][1].type)] += 1
        row["cohorts"] = cohorts
        row["cohort_widths"] = widths

    d = modular_cover(modules, delta=delta, mode=mode, observer=observe)
    for k in (
        "verdict",
        "sites",
        "certified",
        "uncertified",
        "direct_only_extra",
        "random_attempted",
        "random_certified",
        "certificate_error_upper",
        "total_ms",
        "modular",
    ):
        row[k] = d[k]
    return row


def totals(rows, mode="adaptive"):
    g = Counter()
    stats = {
        k: Counter() for k in ("native", "contracts", "induction", "extra_routes", "discharged")
    }
    cohorts = {}
    widths = {}
    for row in rows:
        data = row[mode]
        g["tasks"] += 1
        g["compile_ms"] += row["compiler"]["compile_ms"]
        g["native_ms"] += row["compiler"]["native_ms"]
        for k in (
            "sites",
            "certified",
            "uncertified",
            "direct_only_extra",
            "random_attempted",
            "random_certified",
            "total_ms",
        ):
            g[k] += data[k]
        for k in (
            "previous_certified",
            "previous_direct",
            "newly_certified",
            "prior_conditional_closed",
            "baseline_ms",
        ):
            g[k] += data["modular"][k]
        for k, values in stats.items():
            values.update(data["modular"][k])
        for key, c in data["cohorts"].items():
            cohorts.setdefault(key, Counter()).update(c)
        for key, c in data["cohort_widths"].items():
            widths.setdefault(key, Counter()).update(c)
    return {
        "counts": {k: round(v, 3) for k, v in g.items()},
        "cohorts": cohorts,
        "widths": widths,
        **stats,
    }


def run(path):
    old = json.loads((ROOT / "m45-evidence.json").read_text(encoding="utf8"))
    refs = {(r["group"], r["task"]): r for r in old["cases"]}
    report = {"commit": COMMIT, "suite_delta": "1/1000000000000", "cases": [], "groups": {}}
    rows = report["cases"]
    for group in GROUPS[1:]:
        group_rows = []
        for meta, src in tasks(group):
            ref = refs.pop((group, meta["task"]))
            row = {k: meta[k] for k in ("group", "task", "sha256", "task_sha256")}
            if any(ref[k] != v for k, v in row.items()):
                raise ValueError("unpaired source")
            with compile_units({meta["src"]: src}, data_model=meta["data_model"], modular=True) as (
                _,
                ms,
                compiler,
            ):
                row["compiler"] = compiler
                modes = ("exact", "adaptive") if len(rows) % 2 else ("adaptive", "exact")
                for mode in modes:
                    result = row[mode] = measure(ms, mode, Fraction(1, 40 * 10**12))
                    if (
                        result["prior_trace"] != ref["trace_hash"]
                        or {k: sum(v.values()) for k, v in result["cohorts"].items()}
                        != ref["primary"]
                    ):
                        raise ValueError("different M4.5 denominator population")
                row["same"] = row["adaptive"]["partition"] == row["exact"]["partition"]
            rows.append(row)
            group_rows.append(row)
        report["groups"][group] = totals(group_rows)
        report["total"] = totals(rows)
        print(group, report["groups"][group]["counts"], flush=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    if refs or len(rows) != 40:
        raise ValueError("missing tasks")
    print(report["total"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
