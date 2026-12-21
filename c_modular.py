"""Compose native memory evidence, closed call contexts and inductive LLVM certificates."""

import re
from collections import Counter, defaultdict
from time import perf_counter

from c_batch import prove as prove_batch
from c_flow import Flow, literal
from c_ir import MASK, Check, Graph, signed
from c_llvm import certify, ingest
from c_llvm_induct import Induction, Unsupported, integer, operation
from c_proof import known_bits
from frontend import Unknown
from hybrid import probability


class NativeFlow(Flow):
    def __init__(self, modules):
        super().__init__()
        self.enhanced = False
        self.native = {}
        self.stats = Counter()
        self.typed = defaultdict(list)
        for m in modules:
            if not hasattr(m, "rv46"):
                raise Unknown("missing verified LLVM 18 analysis")
            self.stats.update(m.rv46["stats"])
            for f, d in zip(
                (f for f in m.functions if not f.is_declaration), m.rv46["functions"], strict=True
            ):
                if f.name != d["name"]:
                    raise Unknown("LLVM symbol mismatch")
                self.native[f] = d

    def register(self, fn, defs, preds, calls, returns):
        f = super().register(fn, defs, preds, calls, returns)
        data = self.native[fn]
        f.data46 = data
        f.blocks46 = list(fn.blocks)
        f.code46 = list(defs)
        f.index46 = {v: i for i, v in enumerate(f.code46)}
        if "opcodes" in data and (
            data["opcodes"] != [x.opcode for x in f.code46]
            or data["blocks"] != [len(f.positions(b)) for b in f.blocks46]
        ):
            # A newer bitcode reader may upgrade an intrinsic and insert instructions.
            # Never transfer ordinal-indexed evidence across that boundary.
            self.stats["discarded_functions"] += 1
            data = f.data46 = {"name": fn.name, "closed": False, "uses": 0}
        f.mem46 = {f.code46[i]: (kind, *args) for i, kind, *args in data.get("memory", [])}
        f.entry46 = {f.code46[i]: (arg, off) for i, arg, off in data.get("entry", [])}
        f.actual46 = {
            (f.code46[i], read): f.code46[store] for i, read, store, _, _ in data.get("inputs", [])
        }
        f.loops46 = {f.blocks46[d["header"]]: d for d in data.get("loops", [])}
        for c in calls:
            ops = list(c.operands)
            if ops and (symbol := self.resolve(ops[-1])) is not None:
                self.typed[symbol].append((f, c, ops[:-1]))
        return f

    def resolve(self, symbol):
        if symbol.value_kind.name != "function":
            return None
        if symbol in self.catalog:
            return self.catalog[symbol]
        targets = self.exported.get(symbol.name, ())
        return targets[0] if len(targets) == 1 else None

    def contexts(self, f):
        for fn in self.refs.get(f.fn.name, ()):
            self.ensure(fn)
        return self.typed.get(f.fn, [])

    def closed(self, f):
        return f.data46["closed"] and len(self.contexts(f)) == f.data46["uses"]

    def derive(self, f, v, b, depth):
        if self.enhanced and v in f.args and self.direct and not self.closed(f):
            return "edge" if self.guarded(f, v, b) else None
        return super().derive(f, v, b, depth)

    def memory(self, f, node, depth):
        if self.enhanced:
            fact = f.mem46.get(node)
            if fact:
                kind, *args = fact
                if kind == "all-stores-nonzero":
                    return True
                if kind in ("store", "reload"):
                    source = f.code46[args[0]]
                    if kind == "store":
                        source = next(iter(source.operands))
                    if self.prove(f, source, node.block, depth + 1):
                        return True
            if self.direct and node in f.entry46 and self.closed(f):
                for caller, call, _ in self.contexts(f):
                    store = caller.actual46.get((call, f.index46[node]))
                    if store is None or not self.prove(
                        caller, next(iter(store.operands)), call.block, depth + 1
                    ):
                        return False
                return True
        return super().memory(f, node, depth)

    def strengthen(self, sites):
        self.enhanced = True
        extra = {}
        for direct in (False, True):
            self.direct = direct
            self.memo.clear()
            for k in sites:
                if k in extra:
                    continue
                f, v, b = self.sites[k]
                if self.prove(f, v, b):
                    extra[k] = "closed-call" if direct else "memoryssa"
                    if not direct:
                        origin = f.mem46.get(f.plain(v), ("derived",))[0]
                        self.stats["proved_" + origin] += 1
        return extra


# A finite affine contract is a sparse map with keys ('arg',number),
# ('read',instruction) and ('const',0). Every unknown input invalidates projection.
CONST = ("const", 0)


class Contracts:
    def __init__(self, flow):
        self.flow = flow
        self.cache = {}
        self.requires = {}
        self.formals = {}
        self.returns = {}
        self.writes = {}

    def project(self, f, v, depth=0):
        key = f.fn, v
        if key in self.cache:
            return self.cache[key]
        if depth > 48 or not integer(v):
            return None
        self.cache[key] = None
        k = literal(v)
        expr = None
        if k is not None:
            expr = {CONST: signed(k & MASK)}
        elif v in f.args:
            expr = {("arg", f.args[v]): 1}
        elif v in f.entry46:
            expr = {("read", f.index46[v]): 1}
        elif op := operation(f.defs.get(v)):
            typ, a, b = op
            x = self.project(f, a, depth + 1)
            if x is not None:
                if typ == "*":
                    expr = {k: signed((n * b) & MASK) for k, n in x.items()}
                else:
                    y = self.project(f, b, depth + 1)
                    if y is not None:
                        expr = x.copy()
                        for i, n in y.items():
                            expr[i] = signed((expr.get(i, 0) + (n if typ == "+" else -n)) & MASK)
        if expr is not None:
            expr = {k: v for k, v in expr.items() if v}
        self.cache[key] = expr
        return expr

    def returned(self, f):
        if f.fn not in self.returns:
            rows = [self.project(f, v) for v, _ in f.returns]
            self.returns[f.fn] = rows[0] if rows and all(r == rows[0] for r in rows) else None
        return self.returns[f.fn]

    def write(self, f):
        if f.fn not in self.writes:
            i, _, _ = f.data46["writer"]
            self.writes[f.fn] = self.project(f, next(iter(f.code46[i].operands)))
        return self.writes[f.fn]

    def display(self, f, expr):
        labels = {}
        for (kind, i), n in expr.items():
            if kind == "arg":
                labels[f"arg{i}"] = n
            elif kind == "read":
                p, off = f.entry46[f.code46[i]]
                labels[f"load{i}(arg{p}{off:+})"] = n
        return {"modulus": 1 << 32, "constant": expr.get(CONST, 0), "coefficients": labels}

    def explain(self):
        report = []
        for f in self.flow.frames.values():
            name = f.fn
            pre = self.requires.get(name, [])
            post = self.returns.get(name)
            writer = self.writes.get(name)
            if not pre and post is None and writer is None and name not in self.formals:
                continue
            count = len(self.flow.typed.get(name, ()))
            row = {
                "function": name.name,
                "closed": f.data46["closed"] and count == f.data46["uses"],
                "direct_calls_seen": count,
            }
            if pre:
                row["requires_nonzero"] = [self.display(f, r) for r in pre]
            if name in self.formals:
                row["formal_requirements"] = self.formals[name]
            if post is not None:
                row["return_equals"] = self.display(f, post)
            if writer is not None:
                _, param, offset = f.data46["writer"]
                row["stores"] = {
                    "argument": param,
                    "offset_bytes": offset,
                    "value": self.display(f, writer),
                }
            report.append(row)
        return report


class Engine:
    def __init__(self, flow, discovery):
        self.flow = flow
        self.g = Graph()
        self.g.ri_active = True
        self.contracts = Contracts(flow)
        self.atoms = {}
        self.loops = Induction(self.g, self.atom, discovery)
        self.options = defaultdict(list)
        self.stats = Counter()
        self.memo = {}

    def atom(self, f, v):
        if v.value_kind.name in ("undef_value", "poison_value"):
            raise Unsupported
        if (f.fn, v) not in self.atoms:
            self.atoms[f.fn, v] = self.g.var("ssa" + str(len(self.atoms)), "u").ref
        return self.atoms[f.fn, v]

    def instantiate(self, callee, form, caller, call, args, deps, tags, depth):
        if (
            form is None
            or len(args) != len(callee.args)
            or any(a.type != b.type for a, b in zip(args, callee.args, strict=True))
        ):
            raise Unsupported
        g = self.g
        r = g.num(form.get(CONST, 0))
        for (kind, i), n in form.items():
            if kind == "const":
                continue
            if kind == "arg":
                v = args[i]
            else:
                store = caller.actual46.get((call, i))
                if store is None:
                    raise Unsupported
                v = next(iter(store.operands))
                tags.add("entry-memory")
            t = self.expr(caller, v, deps, tags, depth + 1)
            if n != 1:
                t = g.node("*", g.num(n), t)
            r = t if r == g.zero else g.node("+", r, t)
        return r

    def expr(self, f, v, deps, tags, depth=0):
        if depth > 64 or not integer(v):
            raise Unsupported
        if literal(v) is not None:
            return self.g.num(literal(v))
        key = f.fn, v
        if key not in self.memo:
            local = set()
            used = set()
            ref = self.translate(f, v, local, used, depth)
            self.memo[key] = (ref, local, used)
        ref, local, used = self.memo[key]
        deps.update(local)
        tags.update(used)
        return ref

    def translate(self, f, v, deps, tags, depth):
        g = self.g
        node = f.defs.get(v)
        if op := operation(node):
            typ, a, b = op
            x = self.expr(f, a, deps, tags, depth + 1)
            y = g.num(b) if typ == "*" else self.expr(f, b, deps, tags, depth + 1)
            return g.node(typ, x, y)
        if node is not None and node.opcode == "phi":
            fact = self.loops.lookup(f, node)
            if fact:
                r, checks = fact
                deps.update(checks)
                tags.add("loop")
                return r
        if node in f.mem46:
            kind, *args = f.mem46[node]
            if kind in ("store", "reload"):
                s = f.code46[args[0]]
                v2 = next(iter(s.operands)) if kind == "store" else s
                tags.add("memory")
                return self.expr(f, v2, deps, tags, depth + 1)
            if kind == "effect":
                call = f.code46[args[0]]
                xs = list(call.operands)
                target = self.flow.ensure(xs.pop())
                if (
                    target is None
                    or "opcodes" not in target.data46
                    or target.data46.get("writer") != args[1:]
                ):
                    raise Unsupported
                tags.add("write-summary")
                return self.instantiate(
                    target, self.contracts.write(target), f, call, xs, deps, tags, depth + 1
                )
        if node is not None and node.opcode == "call":
            xs = list(node.operands)
            if xs and (symbol := self.flow.resolve(xs.pop())) is not None:
                target = self.flow.ensure(symbol)
                form = self.contracts.returned(target)
                if form is not None:
                    if target.fn.linkage.name not in ("internal", "private"):
                        tags.add("binding")
                    tags.add("return")
                    return self.instantiate(target, form, f, node, xs, deps, tags, depth + 1)
        return self.atom(f, v)

    def guards(self, f, b, deps, tags):
        path = ()
        seen = {b}
        while len(f.preds[b]) == 1 and len(seen) <= 24:
            prev, cond, truth = f.preds[b][0]
            if prev in seen:
                break
            seen.add(prev)
            b = prev
            cmp = f.defs.get(cond)
            if cmp is None or cmp.opcode != "icmp":
                continue
            op = re.search(r"\bicmp\s+([a-z]+)\s+i32\b", str(cmp))
            if not op or op[1] not in (
                ("ne", "sgt", "slt", "ugt", "ult") if truth else ("eq", "sge", "sle", "uge", "ule")
            ):
                continue
            a, c = cmp.operands
            if str(a.type) != "i32":
                continue
            x = self.expr(f, a, deps, tags)
            y = self.expr(f, c, deps, tags)
            h = x if y == self.g.zero else y if x == self.g.zero else self.g.node("-", x, y)
            if self.g.literal(h) is None:
                path = self.g.guard(path, h, True)
        return path

    def goal(self, f, b, ref, deps, tags):
        g = self.g
        if len(g.checks) >= 50000:
            raise Unknown("modular verification budget")
        path = self.guards(f, b, deps, tags)
        deps.add(len(g.checks))
        if "context" in tags:
            g.summary_sites.add(len(g.checks))
        g.checks.append(Check("zero", path, "llvm", g.one, ref, 0, 0, f.fn.name, None))

    def inventory(self, f, v):
        self.stats["residual_" + str(v.type)] += 1
        x = f.plain(v)
        if x not in f.args:
            return
        closed = self.flow.closed(f)
        count = len(self.flow.contexts(f))
        self.stats["formal_sites"] += 1
        self.stats["formal_" + str(v.type)] += 1
        self.stats["formal_closed" if closed else "formal_open"] += 1
        self.contracts.formals.setdefault(f.fn, []).append(
            {"arg_nonzero": f.args[x], "type": str(x.type), "closed": closed, "calls": count}
        )

    def plan(self, i, f, v, b):
        if not integer(v):
            return
        form = self.contracts.project(f, v)
        if form is not None:
            self.contracts.requires.setdefault(f.fn, []).append(form)
            self.contracts.returned(f)
            self.stats["requirements"] += 1
        deps, tags = set(), set()
        try:
            d = self.expr(f, v, deps, tags)
            if tags:
                self.goal(f, b, d, deps, tags)
                self.options[i].append(("binding" not in tags, tags, deps))
        except Unsupported:
            pass
        if form is None:
            return
        calls = self.flow.contexts(f)
        if not calls or len(calls) > 4096:
            return
        closed = self.flow.closed(f)
        self.stats["closed_sites" if closed else "open_sites"] += 1
        deps, tags = set(), {"context"}
        try:
            for caller, call, args in calls:
                r = self.instantiate(f, form, caller, call, args, deps, tags, 0)
                self.goal(caller, call.block, r, deps, tags)
                self.stats["instances"] += 1
        except Unsupported:
            self.stats["incomplete"] += 1
            return
        self.options[i].append((closed and "binding" not in tags, tags, deps))

    def finish(self, budget, batch, terms, explain):
        g = self.g
        known = known_bits(g)
        solved = {}
        for k, c in enumerate(g.checks):
            if c.kind == "zero":
                if c.b in known:
                    solved[k] = "known"
                elif (c.b, True) in c.path:
                    solved[k] = "guard"
        attempted = set()
        extra, report = prove_batch(
            g, budget, batch, terms, explain, skip=solved, attempted=attempted
        )
        solved.update(extra)
        accepted, assumed, randomized = {}, {}, set()
        self.attempted = {
            i
            for i, options in self.options.items()
            if any(not deps.isdisjoint(attempted) for _, _, deps in options)
        }
        for i, options in self.options.items():
            for closed, tags, deps in options:
                if not deps.issubset(solved):
                    continue
                label = "+".join(sorted(tags))
                if any(solved[j] == "batch-affine" for j in deps):
                    randomized.add(i)
                if closed:
                    accepted[i] = label
                else:
                    assumed[i] = label
                break
        verified = 0
        for record in self.loops.records:
            checks = record.pop("checks")
            record["verified"] = all(k in solved for k in checks)
            verified += int(record["verified"])
        info = {
            "contracts": dict(self.stats),
            "induction": dict(self.loops.stats, verified=verified),
            "obligations": dict(Counter(c.kind for c in g.checks)),
            "discharged": dict(Counter(solved.values())),
            "batch": report,
            "attempted_sites": len(self.attempted),
            "random_sites": len(randomized.intersection(accepted)),
            "random_conditional": len(randomized.intersection(assumed)),
        }
        if explain:
            info["summaries"] = self.contracts.explain()
            info["loops"] = self.loops.records
        return accepted, assumed, info


def modular_cover(
    modules,
    delta="1e-12",
    mode="adaptive",
    term_budget=200000,
    use_residues=True,
    batch="auto",
    scan="indexed",
    discovery="auto",
    explain=False,
    observer=None,
):
    if discovery not in ("off", "auto", "random", "deterministic") or scan not in (
        "indexed",
        "full",
    ):
        raise Unknown("invalid modular analysis mode")
    start = perf_counter()
    total = probability(delta)
    flow = NativeFlow(modules)
    trace = []
    data = ingest(modules, flow, scan == "indexed", trace)
    return finish_modular(
        flow,
        data,
        trace,
        total,
        mode,
        term_budget,
        use_residues,
        batch,
        scan,
        discovery,
        explain,
        observer,
        start,
    )


def finish_modular(
    flow,
    data,
    trace,
    total,
    mode,
    term_budget,
    use_residues,
    batch,
    scan,
    discovery,
    explain,
    observer,
    start,
):
    """Complete only the supplied dense set of obligations on an indexed module."""
    ids = [item[-1] for item in trace]
    tried = set()
    base = certify(
        data,
        total / 2,
        mode,
        term_budget,
        use_residues,
        extra=flow.certificates(True),
        batch=batch,
        trace=trace,
        attempted_ids=tried,
    )
    remaining = {
        i: t[-1]
        for i, t in zip(ids, trace, strict=True)
        if type(i) is int and (t[-1] == "unresolved" or t[-1].startswith("direct-"))
    }
    baseline_ms = round((perf_counter() - start) * 1000, 3)
    extra = flow.strengthen(remaining)
    if mode == "exact":
        if batch != "off":
            batch = "exact"
        if discovery != "off":
            discovery = "deterministic"
    engine = Engine(flow, "random" if discovery == "auto" else discovery)
    for i in remaining:
        engine.inventory(*flow.sites[i][:2])
        if i not in extra:
            engine.plan(i, *flow.sites[i])
    check_start = perf_counter()
    more, assumed, info = engine.finish(total / 2, batch, term_budget, explain)
    info["batch_ms"] = round((perf_counter() - check_start) * 1000, 3)
    extra.update(more)
    conditional = {i: r for i, r in remaining.items() if i not in extra and r.startswith("direct-")}
    for i, r in assumed.items():
        conditional.setdefault(i, "open-" + r)
    elapsed = round((perf_counter() - start) * 1000, 3)
    if observer:
        observer(trace, remaining, extra, conditional, flow, data[0])
    info.update(
        native=dict(flow.stats),
        extra_routes=dict(Counter(extra.values())),
        previous_certified=base["certified"],
        previous_direct=base["direct_only_extra"],
        newly_certified=len(extra),
        prior_conditional_closed=sum(remaining[i].startswith("direct-") for i in extra),
        batch_budget=str(total / 2),
        baseline_ms=baseline_ms,
    )
    routes = Counter(base["variable_routes"])
    routes.update("mod-" + v for v in extra.values())
    random = base["random_certified"] + info["random_sites"]
    base.update(
        context_mode="modular",
        scan=scan,
        modular=info,
        delta=str(total),
        certified=base["certified"] + len(extra),
        uncertified=base["uncertified"] - len(extra),
        variable_routes=dict(routes),
        direct_only_extra=len(conditional),
        direct_only_routes=dict(Counter(conditional.values())),
        random_certified=random,
        rho=random / base["sites"] if base["sites"] else None,
        rho_variable=random / base["variable_sites"] if base["variable_sites"] else None,
        certificate_error_upper=str(
            total if random or info["discharged"].get("batch-affine") else 0
        ),
        random_attempted=len(tried | engine.attempted),
        total_ms=elapsed,
    )
    return base
