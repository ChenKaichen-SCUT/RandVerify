"""Positive arithmetic certificates for LLVM instructions, never a C safety verdict.

The local model quantifies over stable, concrete SSA words on defined prefixes.
Opaque words are independent. No property about reaching an instruction or
about a particular input follows from failure to find a certificate.
"""

import re
from collections import Counter, defaultdict
from time import perf_counter

from c_ir import Check, Graph
from c_proof import lifted, screen
from c_residue import residues
from frontend import Unknown
from hybrid import probability

DIVS = {"sdiv", "udiv", "srem", "urem"}
OPS = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^"}
CMP = {
    "eq": "==",
    "ne": "!=",
    "ult": "u<",
    "ule": "u<=",
    "ugt": "u>",
    "uge": "u>=",
    "slt": "s<",
    "sle": "s<=",
    "sgt": "s>",
    "sge": "s>=",
}


class Slice:
    def __init__(self, graph, instructions, preds):
        self.g = graph
        self.instructions = instructions
        self.preds = preds
        self.refs = {}

    def word(self, v, depth=0):
        if v.value_kind.name == "constant_int":
            return self.g.num(v.get_constant_value())
        if v in self.refs:
            return self.refs[v]
        inst = self.instructions.get(v)
        g = self.g
        if inst is not None and inst.opcode in OPS and depth < 192:
            a, b = inst.operands
            result = g.node(OPS[inst.opcode], self.word(a, depth + 1), self.word(b, depth + 1))
        else:
            # Do not interpret memory, calls, phis, casts or their provenance.
            result = g.var("word" + str(len(g.inputs)), "u").ref
        if v.value_kind.name not in ("undef_value", "poison_value"):
            self.refs[v] = result
        return result

    def guards(self, block):
        # Only an unambiguous chain of predecessor edges. At a merge or
        # back-edge stop instead of guessing which arm established a guard.
        path = ()
        seen = {block}
        while len(self.preds[block]) == 1 and len(seen) <= 16:
            prev, cond, truth = self.preds[block][0]
            if prev in seen:
                break
            seen.add(prev)
            block = prev
            inst = self.instructions.get(cond)
            if inst is None or inst.opcode != "icmp":
                continue
            a, b = inst.operands
            if str(a.type) != "i32":
                continue
            m = re.search(r"\bicmp\s+([a-z]+)\s+i32\b", str(inst))
            if not m or m[1] not in CMP:
                continue
            predicate = self.g.node(CMP[m[1]], self.word(a), self.word(b))
            if self.g.literal(predicate) is None:
                path += ((predicate, truth),)
        return path


def catalogue(modules, flow, indexed):
    """Conservative search over canonical LLVM renderings. When in doubt, scan."""
    all_fns = []
    primary = set()
    refs = defaultdict(list)
    for m in modules:
        definitions = [fn for fn in m.functions if not fn.is_declaration]
        all_fns.extend(definitions)
        if not indexed:
            primary.update(definitions)
            continue
        chunks = str(m).split("\ndefine ")[1:]
        if len(chunks) != len(definitions) or any(
            not re.fullmatch(r"[-A-Za-z0-9_.$]+", fn.name)
            or "@" + fn.name + "(" not in text.partition("\n")[0]
            for fn, text in zip(definitions, chunks, strict=True)
        ):
            primary.update(definitions)
            continue
        for fn, text in zip(definitions, chunks, strict=True):
            if any(op in text for op in DIVS) or '@"' in text:
                primary.add(fn)
            elif flow is not None:
                for target in set(re.findall(r"@([-A-Za-z0-9_.$]+)", text)):
                    refs[target].append(fn)
    if flow is not None:
        flow.prepare(all_fns, refs)
    return all_fns, primary


def read_cfg(f, counts):
    instructions = {}
    preds = defaultdict(list)
    calls, returns, divisions = [], [], []
    for block in f.blocks:
        counts["blocks"] += 1
        last = None
        for last in block.instructions:
            counts["instructions"] += 1
            op = last.opcode
            instructions[last] = last
            if op == "call":
                calls.append(last)
            elif op == "ret":
                returns.append(last)
            elif op in DIVS:
                divisions.append((block, op, last))
        if last is None:
            continue
        operands = list(last.operands)
        edges = [x for x in operands if x.value_kind.name == "basic_block"]
        counts["edges"] += len(edges)
        if last.opcode == "br" and len(operands) == 3:
            # Operand order is condition, false block, true block.
            for truth, dest in enumerate(operands[1:]):
                preds[dest].append((block, operands[0], bool(truth)))
        else:
            for dest in edges:
                preds[dest].append((block, None, False))
    return instructions, preds, calls, returns, divisions


def ingest(modules, flow=None, indexed=False, trace=None):
    g = Graph()
    counts = Counter()
    widths = Counter()
    fns, primary = catalogue(modules, flow, indexed)
    counts["functions"] = len(fns)
    if indexed:
        counts["primary_functions"] = len(primary)
    for number, f in enumerate(fns):
        if f not in primary:
            continue
        instructions, preds, calls, returns, divisions = read_cfg(f, counts)
        interesting = []
        for ordinal, (block, op, last) in enumerate(divisions):
            counts["sites"] += 1
            width = str(last.type)
            widths[width] += 1
            _, d = last.operands
            if trace is not None:
                trace.append([number, ordinal, op, width, "unmodeled"])
            if d.value_kind.name == "constant_int":
                counts["literal"] += 1
                if d.get_constant_value() != 0:
                    counts["constant_proved"] += 1
                    if trace is not None:
                        trace[-1][-1] = "literal"
            elif width in ("i32", "i64"):
                counts["modeled_variable_" + width] += 1
                interesting.append((block, op, d, trace[-1] if trace is not None else None))
        if flow is not None:
            frame = flow.register(f, instructions, preds, calls, returns)
        if not interesting:
            continue
        part = Slice(g, instructions, preds)
        for block, op, d, marker in interesting:
            node = instructions.get(d)
            origin = node.opcode if node is not None else d.value_kind.name
            counts["root_" + origin] += 1
            if node is not None and node.opcode in ("phi", "select"):
                arms = list(node.operands)[1 if node.opcode == "select" else 0 :]
                if arms and all(
                    a.value_kind.name == "constant_int" and a.get_constant_value() != 0
                    for a in arms
                ):
                    counts["literal_arms"] += 1
                    if marker is not None:
                        marker[-1] = "literal-arms"
                    continue
            # Only the low 32 bits of i64 arithmetic are modeled. A nonzero
            # projection implies the whole word is nonzero. Never truncate
            # a full-width disequality into a guard on the low word.
            path = part.guards(block)
            value = part.word(d)
            try:
                degree = lifted(g, [value])[value][2]
                counts["nonlinear" if degree >= 2 else "degree_le_1"] += 1
            except OverflowError:
                counts["degree_unknown"] += 1
            if flow is not None:
                flow.sites[len(g.checks)] = (frame, d, block)
            if marker is not None:
                marker[-1] = len(g.checks)
            g.checks.append(Check("zero", path, op, g.one, value, 0, 0, "", ""))
    return g, counts, widths


def cover(
    modules,
    delta="1e-12",
    mode="adaptive",
    term_budget=200000,
    use_residues=True,
    context="local",
    batch="auto",
    scan="indexed",
    discovery="auto",
    explain=False,
):
    from c_flow import Flow

    if context == "modular":
        from c_modular import modular_cover

        return modular_cover(
            modules, delta, mode, term_budget, use_residues, batch, scan, discovery, explain
        )
    if context not in ("off", "local", "direct"):
        raise Unknown("invalid context mode")
    start = perf_counter()
    flow = Flow() if context != "off" else None
    if scan not in ("indexed", "full"):
        raise Unknown("expected indexed or full scan")
    data = ingest(modules, flow, indexed=scan == "indexed")
    extra = flow.certificates(context == "direct") if flow is not None else None
    result = certify(data, delta, mode, term_budget, use_residues, extra=extra, batch=batch)
    result["context_mode"] = context
    result["scan"] = scan
    result["total_ms"] = round((perf_counter() - start) * 1000, 3)
    result["extract_ms"] = round(result["total_ms"] - result["proof_ms"], 3)
    return result


def certify(
    data,
    delta="1e-12",
    mode="adaptive",
    term_budget=200000,
    use_residues=True,
    *,
    extra=None,
    batch="off",
    trace=None,
    attempted_ids=None,
):
    from c_batch import prove as prove_batch

    if mode not in ("adaptive", "exact") or not 0 <= term_budget <= 2_000_000:
        raise Unknown("expected adaptive or exact proof mode")
    target = probability(delta)
    if mode == "exact" and batch != "off":
        batch = "exact"
    budget = target / (2 + int(batch in ("auto", "online", "random")))
    g, counts, widths = data
    built = perf_counter()
    attempted = set() if attempted_ids is None else attempted_ids
    exact = mode == "exact"
    solved, pit = screen(g, budget, exact, term_budget, attempted=attempted)
    residual = {}
    if use_residues:
        residual = residues(g, solved, budget, exact, term_budget, attempted=attempted)
    baseline = len(solved) + counts["constant_proved"] + counts["literal_arms"]
    local, conditional, metrics = extra or ({}, {}, {})
    for i, route in local.items():
        solved.setdefault(i, route)
    new, stats = prove_batch(g, budget, batch, term_budget, skip=solved, attempted=attempted)
    solved.update(new)
    if trace is not None:
        for t in trace:
            k = t[-1]
            if type(k) is int:
                t[-1] = solved.get(k, conditional.get(k, "unresolved"))
    conditional_routes = Counter(v for i, v in conditional.items() if i not in solved)
    routes = Counter(solved.values())
    if counts["literal_arms"]:
        routes["literal-arms"] = counts["literal_arms"]
    randomized = sum(v for k, v in routes.items() if k.startswith("pit-") or k == "batch-affine")
    sites = counts["sites"]
    variable = sites - counts["literal"]
    proven = counts["constant_proved"] + sum(routes.values())
    return {
        "verdict": "UNKNOWN",
        "scope": "LLVM local arithmetic certificates, all defined functions",
        "reason": "partial IR coverage only, no source verdict",
        "mode": mode,
        "cfg": dict(counts),
        "widths": dict(widths),
        "sites": sites,
        "variable_sites": variable,
        "modeled_variable_i32": counts["modeled_variable_i32"],
        "modeled_variable_i64_low": counts["modeled_variable_i64"],
        "certified": proven,
        "uncertified": sites - proven,
        "constant_certified": counts["constant_proved"],
        "variable_routes": dict(routes),
        "random_attempted": len(attempted),
        "local_baseline": baseline,
        "direct_only_extra": sum(conditional_routes.values()),
        "direct_only_routes": dict(conditional_routes),
        "context_metrics": metrics,
        "affine_batch": stats,
        "random_certified": randomized,
        "rho": randomized / sites if sites else None,
        "rho_variable": randomized / variable if variable else None,
        "delta": str(target),
        "certificate_error_upper": str(target if randomized else 0),
        "batches": [
            {k: b[k] for k in ("degree_sum", "bits_per_coordinate", "joint_bound")}
            for b in (pit, residual)
            if b.get("candidates")
        ],
        "proof_ms": round((perf_counter() - built) * 1000, 3),
    }
