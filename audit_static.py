"""Check the recorded run without importing target code or taking a new random draw."""

import json
from fractions import Fraction
from pathlib import Path

from dense_ast import DENSE_SHA, DenseLowering
from static_matrix import newton_graph


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid recorded evidence: {label}")


def audit(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    delta = Fraction(rows["delta_per_run"])
    require(0 < delta < 1, "delta")
    failures = {"extra_unit", "all_orders_bug", "false_property"}
    seen = set()
    for r in rows["shop"]:
        name = r["case"]
        slots = r["attempt_cap"]
        require(
            len(r["attempts"]) <= slots and Fraction(r["allocated_per_attempt"]) * slots <= delta,
            name,
        )
        for a in r["attempts"]:
            if "random" in a:
                rnd = a["random"]
                q = Fraction(rnd["degree_sum"], 1 << rnd["bits_per_coordinate"])
                require(
                    q
                    == Fraction(rnd["simultaneous_upper"])
                    <= Fraction(r["allocated_per_attempt"]),
                    name,
                )
        if name not in failures:
            require(r["verdict"] in ("VALID", "PROBABLY_VALID"), name)
            require(Fraction(r["error_upper"]) <= delta, name)
            if r["deterministic"]:
                require(r["verdict"] == "VALID" and r["error_upper"] == "0", name)
            if name == "all_orders":
                require(
                    r["attempts"][-1]["induction"]
                    == {"rule": "all finite lengths", "base": 5, "step": 5},
                    name,
                )
            continue
        seen.add(name)
        require(r["verdict"] == "FAIL", name)
        c = r["properties"]["shop.orders.settle"]["counterexample"]
        args = c["arguments"]
        a, b = args["pair"]
        require(min(a, b) >= 0 and args["enabled"], name)
        require(len(args["orders"]) == (1 if name == "all_orders_bug" else 2), name)
        for price, count in args["orders"]:
            if name == "false_property":
                require(min(price, count) >= 0, name)
            fee = price * count
            if 0 <= fee <= a:
                a, b = a - fee, b + fee + int(name != "false_property")
        require([a, b] == c["result"], name)
        require(
            b != args["pair"][1] if name == "false_property" else a + b != sum(args["pair"]), name
        )
    require(seen == failures, "counterexample coverage")

    layers = {(r["depth"], r["configuration"]): r for r in rows["layers"]}
    for d in (8, 14, 16):
        a, b = layers[d, "modular"], layers[d, "modular exact"]
        require(a["verdict"] == "PROBABLY_VALID" and b["verdict"] == "VALID", d)
        require(a["nodes"] == b["nodes"] and a["replaced"] == b["replaced"] == 2 * d, d)
        require(Fraction(a["error_upper"]) <= delta and b["error_upper"] == "0", d)
        full = layers[d, "inline"]
        if d < 16:
            require(full["verdict"] == "PROBABLY_VALID" and full["nodes"] > a["nodes"], d)
        else:
            require(full["verdict"] == "UNKNOWN", d)

    matrix = {(c["n"], c["method"]): c for c in rows["matrix"]}
    for n in (3, 6, 20):
        g = DenseLowering(n)
        d = max([n] + [g.p.nodes[x.i].degree + n - i for i, x in enumerate(g.coeff)])
        p = newton_graph(g)
        for method in ["det", "newton", "exact"] + (["z3", "cvc5"] if n < 20 else []):
            r = matrix[n, method]
            require(r["dense_sha256"] == DENSE_SHA and r["kernel_nodes"] == g.kernel_nodes, n)
            require(r["calls"] == dict(g.calls), n)
            require(r["nodes"] == (g.kernel_nodes if method == "det" else len(p.nodes)), n)
            if method in ("det", "newton"):
                if method == "det":
                    q = Fraction(d, 1 << r["bits_per_coordinate"])
                    require(r["total_degree_bound"] == d and r["coordinates"] == n * n + 1, n)
                else:
                    deg = sum(p.nodes[a.root].degree for a in p.obligations)
                    q = Fraction(deg, 1 << r["random"]["bits_per_coordinate"])
                    require(
                        r["random"]["degree_sum"] == deg and r["plan"] == {"identity": n + 1}, n
                    )
                require(
                    r["verdict"] == "PROBABLY_VALID" and q == Fraction(r["error_upper"]) <= delta, n
                )
            elif n == 20:
                require(r["verdict"] == "UNKNOWN" and "budget" in r["reason"], n)
            else:
                require(r["verdict"] == "VALID" and r["error_upper"] == "0", n)
    print(
        "Checked three shop witnesses, contract budgets, layer counts, matrix degrees and verdicts."
    )


if __name__ == "__main__":
    audit(Path(__file__).with_name("static-results.json"))
