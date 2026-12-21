"""Reusable scalar contracts over acyclic, side-effect-free call graphs."""

from collections import Counter
from copy import copy
from dataclasses import replace

from pycparser import c_ast as C

from c_induct import walk
from c_ir import Check, Graph, Value
from c_objects import scalar
from c_proof import screen
from c_residue import residues
from c_ri import project_return, rhs
from c_solver import Solver
from frontend import Unknown


def candidates(f):
    counts = Counter()
    children = {}
    for name, fn in f.functions.items():
        allowed = all(isinstance(t, str) for _, t in f.declarations[name][1])
        deps = set()
        for node in walk(fn.body):
            if isinstance(node, (C.While, C.For, C.DoWhile, C.Struct, C.PtrDecl, C.ArrayDecl)):
                allowed = False
            if isinstance(node, C.FuncCall):
                if isinstance(node.name, C.ID):
                    counts[node.name.name] += 1
                    deps.add(node.name.name)
                else:
                    allowed = False
        if allowed:
            children[name] = deps
    # Least fixed point. A recursive component, unknown function or
    # nondeterministic primitive can never enter the set.
    pure = set()
    for _ in range(32):
        added = {k for k, v in children.items() if k not in pure and v <= pure}
        if not added:
            break
        pure.update(added)
    return {k for k in pure if counts[k] >= 2}


class Summaries:
    def __init__(self, delta, mode, terms, timeout, residue):
        self.delta = delta
        self.exact = mode == "exact"
        self.terms = terms
        self.timeout = timeout
        self.residue = residue
        self.templates = {}
        self.report = {}
        self.postconditions = {}
        self.risk = False

    def plan(self, f):
        self.names = set(candidates(f))
        self.batch = self.delta / (max(1, len(self.names)) * (1 + int(self.residue)))

    def build(self, f, key):
        t = copy(f)
        g = t.g = Graph()
        t.steps = 0
        t.stack = []
        t.used = set()
        t.summaries = self
        t.induction = []
        args = [g.var(k, kind) for k, kind in f.declarations[key][1]]
        value = t.call(key, args, ())
        if t.induction or len(g.inputs) != len(args):
            raise Unknown("summary requires a pure scalar function")
        solved, stats = screen(g, self.batch, self.exact, self.terms)
        nz = residues(g, solved, self.batch, self.exact, self.terms) if self.residue else {}
        # Only unsatisfiability is reusable. A satisfying instantiation of
        # formal parameters says nothing about the actual caller.
        solver = None
        queries = 0
        for k, c in enumerate(g.checks):
            if k in solved or queries >= 16:
                continue
            if c.kind == "zero" and c.b in g.inputs and not c.path:
                continue
            if solver is None:
                solver = Solver(g, self.timeout)
            checker = solver.z.Solver()
            checker.set(timeout=min(self.timeout, 250))
            checker.add(solver.bad(c))
            queries += 1
            if checker.check() == solver.z.unsat:
                solved[k] = "smt"
        residual = [c for k, c in enumerate(g.checks) if k not in solved]
        self.risk |= any(v.startswith("pit-") for v in solved.values())
        self.report[key] = {
            "calls": 0,
            "reuses": 0,
            "body_builds": 1,
            "nodes": len(g.nodes),
            "universal": dict(Counter(solved.values())),
            "residual": len(residual),
            "queries": queries,
            "per_batch": str(self.batch),
            "random": stats,
            "residue": nz,
            "zero_sites": sum(c.kind == "zero" for c in g.checks),
            "universal_zero": sum(g.checks[k].kind == "zero" for k in solved),
            "dependencies": sorted(t.used - {key}),
            "requires_nonzero": [
                {"formal": g.inputs[c.b][0], "path_conditions": len(c.path), "origin": c.function}
                for c in residual
                if c.kind == "zero" and c.b in g.inputs
            ],
        }
        if f.ri and not t.induction and value.kind in ("u", "s"):
            try:
                post = project_return(g, tuple(g.inputs), value.ref, f.ri == "random")
            except OSError:
                post = None
            if post:
                self.postconditions[key] = post
        # Materialize only the slice needed by the result and residual preconditions.
        roots = [value.ref]
        for c in residual:
            roots.extend([c.a, c.b, *(i for i, _ in c.path)])
        live = set()
        while roots:
            i = roots.pop()
            if i not in live:
                live.add(i)
                op, operands = g.nodes[i]
                if op not in ("num", "var"):
                    roots.extend(operands)
        plan = [(i, *g.nodes[i]) for i in sorted(live)]
        return tuple(g.inputs), plan, value, residual, {}

    def apply(self, f, key, args, path):
        if key not in self.templates:
            self.templates[key] = self.build(f, key)
        inputs, plan, result, residual, cache = self.templates[key]
        report = self.report[key]
        f.used.update(report["dependencies"])
        report["calls"] += 1
        report["reuses"] = report["calls"] - 1
        actual = tuple(scalar(v).ref for v in args)
        g = f.g
        env = cache.get(actual)
        if env is None:
            env = dict(zip(inputs, actual, strict=True))
            for i, op, params in plan:
                if op == "num":
                    env[i] = g.num(params[0])
                elif op != "var":
                    env[i] = g.node(op, *(env[p] for p in params))
            if len(cache) < 128:
                cache[actual] = env
        for c in residual:
            context = path
            for i, truth in c.path:
                context = g.guard(context, env[i], truth)
            if context is None:
                continue
            if len(g.checks) >= 20000:
                raise Unknown("obligation budget")
            if c.kind == "zero":
                g.summary_sites.add(len(g.checks))
            g.checks.append(replace(c, a=env[c.a], b=env[c.b], path=context))
        original = env[result.ref]
        if g.ri_active and key in self.postconditions:
            if len(g.checks) >= 20000:
                raise Unknown("obligation budget")
            post = self.postconditions[key]
            refs = {name: a for (name, _), a in zip(f.declarations[key][1], actual, strict=True)}
            projected = rhs(g, post, refs)
            loc = f.functions[key].coord
            g.checks.append(
                Check(
                    "invariant",
                    path,
                    "ri-summary",
                    original,
                    projected,
                    loc.line,
                    loc.column,
                    key,
                    None,
                    loc.file,
                )
            )
            report["postcondition"] = post
            report["post_instances"] = report.get("post_instances", 0) + 1
            original = projected
        return Value(original, result.kind)


def replay_full(source, entry, unwind, defines, reach, witness):
    from c_frontend import Frontend

    graph = Frontend(source, entry, unwind, defines, loops="bounded", reach=reach).g
    data = {i: witness["inputs"][name] & 0xFFFFFFFF for i, (name, _) in graph.inputs.items()}
    k = graph.replay(data)
    if k is None or graph.checks[k].kind != witness["kind"]:
        raise Unknown("summary witness not reproduced with full inlining")
    full = graph.witness(k, data)
    full["replay"] = "fully inlined 32-bit graph"
    full["inlined_obligation"] = full["obligation"]
    full["obligation"] = witness["obligation"]
    if any(
        full[name] != witness[name] for name in ("file", "line", "column", "function", "operator")
    ):
        raise Unknown("different first violation with inlining")
    return full
