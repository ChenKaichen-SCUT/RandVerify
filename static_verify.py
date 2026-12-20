"""One fixed source snapshot, external contracts, and checked procedure summaries."""

import argparse
import ast
import json
import operator
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from engine import concrete_values, exact, replay_file
from fold_rule import recognize
from frontend import Flag, Program, Unknown
from hybrid import probability, verify_vcs
from modules import Modules, shape, tree_map

PASS = ("VALID", "PROBABLY_VALID")
ERRORS = (
    Unknown,
    ValueError,
    SyntaxError,
    RecursionError,
    TypeError,
    OSError,
    ImportError,
    OverflowError,
    MemoryError,
    RuntimeError,
    KeyError,
    IndexError,
)


def formula(text):
    if not isinstance(text, str):
        raise Unknown("contract clauses must be expression strings")
    expr = ast.parse(text, mode="eval").body
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id == "len"
        ):
            raise Unknown("only len may be called from a contract")
    return expr


@dataclass
class Contract:
    types: tuple
    requires: list
    ensures: list
    labels: list

    @classmethod
    def read(cls, fn, spec):
        if not isinstance(spec, dict) or spec.keys() - {"types", "requires", "ensures"}:
            raise Unknown(f"unexpected contract fields for {fn.name}")
        names = [arg.arg for arg in fn.args.args]
        if "result" in names or "len" in names:
            raise Unknown("result and len are reserved in contracts")
        supplied = spec.get("types", {})
        if not isinstance(supplied, dict) or supplied.keys() - set(names):
            raise Unknown(f"unknown parameter in {fn.name}")
        types = []
        for arg in fn.args.args:
            t = arg.annotation
            if arg.arg in supplied:
                given = formula(supplied[arg.arg])
                if t and ast.dump(t) != ast.dump(given):
                    raise Unknown(f"type disagreement for {fn.name}.{arg.arg}")
                t = given
            if t is None:
                raise Unknown(f"missing type for {fn.name}.{arg.arg}")
            types.append(t)
        pre, post = spec.get("requires", []), spec.get("ensures")
        if not isinstance(pre, list) or not isinstance(post, list) or not post:
            raise Unknown("expected a nonempty ensures list and an optional requires list")
        return cls(tuple(types), list(map(formula, pre)), list(map(formula, post)), post)


@dataclass
class Summary:
    contract: Contract
    input_shape: tuple
    output_shape: object
    probabilistic: bool


def integer_output(t):
    return all(map(integer_output, t)) if isinstance(t, tuple) else t == "int"


class StaticGraph(Program):
    """Callees may be replaced only by postconditions proved earlier in this run."""

    def __init__(self, modules, entry, summaries):
        self._init_graph("", entry)
        self.functions = modules.symbols
        self.check_range_binding = modules.functions
        self.summaries = summaries
        self.assumptions = []
        self.used = Counter()
        self.fresh = 0
        self.inlined = Counter()

    def arbitrary(self, t):
        if t != "int":
            raise Unknown("summary results must consist of integers")
        self.fresh += 1
        self.inputs.append(f"@return{self.fresh}")
        return self.new("in", len(self.inputs) - 1, 0, 0, 0, 1)

    def call(self, f, argv, is_entry=False):
        args = tuple(argv)
        summary = self.summaries.get(f.name)
        if summary is None or shape(args) != summary.input_shape:
            self.inlined[f.name] += 1
            return super().call(f, argv, is_entry)
        self.used[f.name] += 1
        c = summary.contract
        env = dict(zip((x.arg for x in f.args.args), args))
        # A complete scalar equation gives an exact expression over the inputs.
        if not c.requires and len(c.ensures) == 1:
            t = c.ensures[0]
            if (
                isinstance(t, ast.Compare)
                and len(t.ops) == 1
                and isinstance(t.ops[0], ast.Eq)
                and isinstance(t.left, ast.Name)
                and t.left.id == "result"
                and not any(
                    isinstance(x, ast.Name) and x.id == "result" for x in ast.walk(t.comparators[0])
                )
            ):
                return self.integer(self.expr(t.comparators[0], env), t)
        result = tree_map(summary.output_shape, self.arbitrary)
        pre = [self.condition(e, env) for e in c.requires]
        env["result"] = result
        # One unconditional component equality may eliminate a free result.
        # For every real result, choosing that same tuple before substitution
        # reproduces the real result, including when the RHS mentions it.
        if not pre and len(c.ensures) == 1 and isinstance(result, tuple):
            t = c.ensures[0]
            if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                lhs = t.left
                if (
                    isinstance(lhs, ast.Subscript)
                    and isinstance(lhs.value, ast.Name)
                    and lhs.value.id == "result"
                    and isinstance(lhs.slice, ast.Constant)
                    and type(lhs.slice.value) is int
                    and 0 <= lhs.slice.value < len(result)
                ):
                    items = list(result)
                    items[lhs.slice.value] = self.integer(self.expr(t.comparators[0], env), t)
                    return tuple(items)
        # Encode a violation of Pre(args) => Post(args, result) by a bit.
        # With a false precondition this imposes no restriction on the caller.
        for clause in c.ensures:
            bad = self.choice(self.condition(clause, env), self.number(0), self.number(1), clause)
            for guard in reversed(pre):
                bad = self.choice(guard, bad, self.number(0), clause)
            self.assumptions.append(bad)
        return result

    def post(self, c, env, guards, phase=""):
        for i, (t, label) in enumerate(zip(c.ensures, c.labels), 1):
            assertion = ast.Assert(t, ast.Constant(phase + label))
            assertion.lineno = i
            self.statements([assertion], env, guards, True)

    def lower_contract(self, fn, c, timeout_ms):
        self.fold = fold = recognize(fn, c)
        instance = fold.specialize(c, 1) if fold else c
        argv = tuple(self.input_value(arg.arg, t) for arg, t in zip(fn.args.args, instance.types))
        env = {a.arg: v for a, v in zip(fn.args.args, argv)}
        if fold:
            # Declare all inputs before creating predicate bits.
            head = self.input_value("@head", c.types[fold.state])
        guards = [self.condition(t, env) for t in c.requires]
        if guards:
            # Check satisfiability separately. An impossible domain is inconclusive.
            t = ast.parse("assert 0 == 1").body[0]
            self.statements([t], env, guards, True)
            feasibility = exact(self, timeout_ms)
            self.obligations.clear()
            if feasibility["verdict"] == "VALID":
                raise Unknown("precondition has no admissible input")
            if feasibility["verdict"] != "FAIL":
                raise Unknown("precondition feasibility unresolved")
        self.arguments = env.copy()
        if fold:
            initial = argv[fold.state]
            self.post(c, {**env, "result": initial}, guards, "base ")
            hypothesis = {**env, "result": head}
            guards += [self.condition(t, hypothesis) for t in c.ensures]
            argv = tuple(head if j == fold.state else v for j, v in enumerate(argv))
            self.induction = {
                "rule": "all finite lengths",
                "base": len(c.ensures),
                "step": len(c.ensures),
            }
        self.result = self.call(fn, argv)
        if fold and shape(self.result) != shape(head):
            raise Unknown("the accumulator must retain its shape")
        env["result"] = self.result
        if self.assumptions:
            total = self.assumptions[0]
            for r in self.assumptions[1:]:
                total = self.binary("+", total, r, fn)
            flag = Flag(1 << (len(self.flags) + len(self.predicates)))
            self.predicates.append((operator.eq, total, self.number(0)))
            guards.append(flag)
        self.post(c, env, guards, "step " if fold else "")
        # A theorem about a sequence must not be mistaken for a length-one summary.
        return None if fold else shape(argv), shape(self.result)

    def counterexample(self, out):
        if self.used:
            raise Unknown("abstract witnesses cannot establish source failure")
        w = out["witness"]
        check = replay_file(self, w)
        if check["failed_id"] != out["failed_id"]:
            raise Unknown("witness replay mismatch")
        data = [w["integers"].get(k, 0) for k in self.inputs]
        flags = [k in w["true_flags"] for k in self.flags]
        values = concrete_values(self, data, sum(1 << j for j, b in enumerate(flags) if b))

        def read(x):
            if isinstance(x, Flag):
                return bool(self.guard_value(x.bit, flags, values)) ^ x.negated
            return values[x]

        return {
            "target": self.entry,
            "clause": out["failed_id"],
            "violated": out["assertion"],
            "arguments": {k: tree_map(v, read) for k, v in self.arguments.items()},
            "result": tree_map(self.result, read),
            "checked_on": "fully inlined graph",
        }


def reachable(modules, roots):
    order, seen = [], set()

    def visit(name):
        if name not in seen:
            seen.add(name)
            for callee in modules.defs[name][1]:
                visit(callee)
            order.append(name)

    for name in roots:
        modules.version(name)
        visit(name)
    return order


def short_witness(modules, name, c, fold, timeout_ms):
    """Only refute a failed induction with a concrete reachable prefix."""
    for size in (0, 1, 2):
        g = StaticGraph(modules, name, {})
        g.lower_contract(modules.defs[name][0], fold.specialize(c, size), timeout_ms)
        out = exact(g, timeout_ms)
        if out["verdict"] == "FAIL":
            return g.counterexample(out)
    return None


def verify_snapshot(
    sources,
    properties,
    lemmas=None,
    *,
    delta="1e-12",
    inline=False,
    deterministic=False,
    timeout_ms=5000,
    limit=500_000,
    explain=False,
):
    """No previous program state or cached result is consulted."""
    start = perf_counter()
    report = {
        "scope": "fixed snapshot",
        "mode": "inline" if inline else "modular",
        "deterministic": deterministic,
        "attempts": [],
        "properties": {},
    }
    try:
        target = probability(delta)
        if lemmas is None:
            lemmas = {}
        if not isinstance(properties, dict) or not properties or not isinstance(lemmas, dict):
            raise Unknown("specify a nonempty properties object and optional lemmas")
        if properties.keys() & lemmas.keys():
            raise Unknown("a target may not also be an auxiliary lemma")
        if limit < 1 or timeout_ms < 1:
            raise Unknown("positive resource budgets required")
        modules = Modules()
        modules.load(sources)
        order = reachable(modules, properties)
        if lemmas.keys() - set(order):
            raise Unknown("a proposed lemma is outside the property dependency graph")
        report.update(
            reachable=order,
            modules=len(sources),
            definitions=len(modules.defs),
            outside_scope=sorted(modules.defs.keys() - set(order)),
            delta=str(target),
        )
        specs = {
            name: Contract.read(modules.defs[name][0], spec) for name, spec in properties.items()
        }
        if not inline:
            specs.update(
                {name: Contract.read(modules.defs[name][0], s) for name, s in lemmas.items()}
            )
        # One pre-allocated slot per scheduled attempt, including possible refinements.
        slots = len(specs) if inline else 2 * len(specs)
        budget = target / slots
        report.update(attempt_cap=slots, allocated_per_attempt=str(0 if deterministic else budget))
        proven = {}

        def prove(name, summaries):
            t0 = perf_counter()
            graph = StaticGraph(modules, name, summaries)
            c = specs[name]
            row = {"function": name, "role": "property" if name in properties else "lemma"}
            report["attempts"].append(row)
            try:
                ins, outs = graph.lower_contract(modules.defs[name][0], c, timeout_ms)
                if graph.induction:
                    row["induction"] = graph.induction
                row["build_ms"] = round((perf_counter() - t0) * 1000, 3)
                out = verify_vcs(
                    graph,
                    budget,
                    adaptive=True,
                    deterministic=deterministic,
                    limit=limit,
                    timeout_ms=timeout_ms,
                    explain=explain,
                )
                for field in ("plan", "discharged", "reason", "conditions", "smt_nodes", "random"):
                    if field in out:
                        row[field] = out[field]
                if "error_upper" in out:
                    row["local_error_upper"] = out["error_upper"]
                result = out["verdict"]
                if result == "UNKNOWN" and graph.fold and not graph.used and "vc_witness" in out:
                    witness = short_witness(modules, name, c, graph.fold, timeout_ms)
                    if witness:
                        row["counterexample"] = witness
                        row.pop("reason", None)
                        result = "FAIL"
                elif result == "FAIL":
                    if graph.used:
                        row["status"] = "REFINE"
                        return None
                    row["counterexample"] = graph.counterexample(out)
                row["local_verdict"] = result
                risk = result == "PROBABLY_VALID" or any(
                    summaries[k].probabilistic for k in graph.used
                )
                row["status"] = "PROBABLY_VALID" if result in PASS and risk else result
                if result == "FAIL" and row["role"] == "lemma":
                    row["status"] = "REJECTED_LEMMA"
                if result in PASS:
                    return Summary(c, ins, outs, risk)
            except ERRORS as exc:
                row.update(status="UNKNOWN", reason=str(exc) or type(exc).__name__)
            finally:
                row.update(
                    nodes=len(graph.nodes),
                    calls_replaced=dict(graph.used),
                    inlined=dict(graph.inlined),
                    ms=round((perf_counter() - t0) * 1000, 3),
                )
            return None

        for name in order:
            if name not in specs:
                continue
            fact = prove(name, proven)
            last = report["attempts"][-1]
            if fact is None and last["calls_replaced"]:
                fact = prove(name, {})
                last = report["attempts"][-1]
            if (
                fact is not None
                and fact.input_shape is not None
                and not inline
                and integer_output(fact.output_shape)
            ):
                proven[name] = fact
            if name in properties:
                report["properties"][name] = {
                    k: last[k] for k in ("status", "reason", "counterexample") if k in last
                }
        statuses = {r["status"] for r in report["properties"].values()}
        report["verdict"] = next(
            x for x in ("FAIL", "UNKNOWN", "PROBABLY_VALID", "VALID") if x in statuses
        )
        if report["verdict"] in PASS:
            report["error_upper"] = str(target if report["verdict"] == "PROBABLY_VALID" else 0)
    except ERRORS as e:
        report.update(verdict="UNKNOWN", reason=str(e) or type(e).__name__)
    report["total_ms"] = round((perf_counter() - start) * 1000, 3)
    return report


def load_snapshot(path):
    def unique(items):
        d = dict(items)
        if len(items) != len(d):
            raise Unknown("duplicate manifest key")
        return d

    obj = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(obj, dict) or obj.keys() - {"modules", "properties", "lemmas"}:
        raise Unknown("expected modules, properties and optional lemmas")
    if not isinstance(obj.get("modules"), dict):
        raise Unknown("expected a module map")
    sources = {
        m: (path.parent / f).read_text(encoding="utf-8-sig") for m, f in obj["modules"].items()
    }
    return sources, obj["properties"], obj.get("lemmas", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--delta", default="1e-12")
    parser.add_argument("--inline", action="store_true")
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--max-states", type=int, default=500000)
    args = parser.parse_args()
    try:
        report = verify_snapshot(
            *load_snapshot(args.snapshot),
            delta=args.delta,
            inline=args.inline,
            deterministic=args.exact,
            explain=args.explain,
            timeout_ms=args.timeout_ms,
            limit=args.max_states,
        )
        print(json.dumps(report, indent=2))
    except ERRORS as exc:
        report = {"verdict": "UNKNOWN", "reason": str(exc) or type(exc).__name__}
        print(json.dumps(report))
    return {"FAIL": 1, "UNKNOWN": 2}.get(report["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
