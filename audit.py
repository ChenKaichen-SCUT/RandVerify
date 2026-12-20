"""Audit the published one-shot records without rerunning expensive solvers."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from dafny_export import method
from engine import replay_file
from frontend import Unknown
from hybrid import partition
from milestone import fixture, native, METHODS, NAMES, BAD

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    rows = {}
    tally = {key: Counter() for key in METHODS}
    replays = 0
    bounds = []
    for fname in ("milestone-results.json", "induction-results.json"):
        raw = json.loads((ROOT / fname).read_text(encoding="utf-8"))
        require(raw["repeats"] == 1 and Fraction(raw["delta"]) == Fraction(1, 10**12), fname)
        require(not rows.keys() & raw["cases"].keys(), "duplicate workload")
        rows.update(raw["cases"])
    require(set(rows) == set(NAMES), "incomplete run")
    for name in NAMES:
        row = rows[name]
        require((row["expected"] == "violated") == (name in BAD), name)
        make, src = fixture(name)
        p = make()
        require(set(row["runs"]) == set(METHODS), name)
        for mode, r in row["runs"].items():
            result = r["verdict"]
            tag = name + " " + mode
            require(result in ("VALID","PROBABLY_VALID","UNKNOWN","SKIPPED","ALARM","FAIL"), tag)
            tally[mode][result] += 1
            if "nodes" in r:
                require((r["nodes"], r["assertions"]) == (len(p.nodes), len(p.obligations)), tag)
            if "dfy_sha256" in r:
                require(sha256(method(p).encode()).hexdigest() == r["dfy_sha256"], tag)
            if result in ("VALID", "PROBABLY_VALID"):
                require(name not in BAD, tag)
            elif result == "FAIL":
                require(name in BAD and r["native_replay"] is True, tag)
                require(replay_file(p, r["witness"])["line"] == r["line"], tag)
                require(native(p, name, src, r), tag)
                replays += 1
            elif result == "ALARM":
                require(mode == "dafny" and name in BAD, tag)
            elif result == "SKIPPED":
                require(mode == "dafny" and len(p.nodes) > raw["dafny_node_limit"], tag)
        h = row["runs"]["hybrid"]
        plan = partition(p)
        require(Counter(plan) == Counter(h["plan"]), name)
        require(h["verdict"] in ("FAIL","PROBABLY_VALID","VALID"), name)
        if h["verdict"] == "FAIL":
            continue
        require(sum(h["discharged"].values()) == len(p.obligations), name)
        cost = sum(p.nodes[a.root].degree + p.nodes[a.root].flags.bit_count()
                   for a, route in zip(p.obligations, plan) if route == "identity")
        if h["verdict"] == "PROBABLY_VALID":
            require(cost == h["random"]["degree_sum"], name)
            bound = Fraction(cost, 1 << h["random"]["bits_per_coordinate"])
        else:
            bound = Fraction(0)
        require(bound == Fraction(h["error_upper"]) <= Fraction(h["requested_delta"])
                == Fraction(1,10**12), name)
        bounds.append(bound)
    print(len(rows), "cases,", replays, "native replays, largest recorded bound", max(bounds))
    for mode, counts in tally.items():
        print(mode, dict(counts))


if __name__ == "__main__":
    audit()
