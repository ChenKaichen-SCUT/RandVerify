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


def ingest(modules):
    g = Graph()
    counts = Counter()
    widths = Counter()
    for m in modules:
        for f in m.functions:
            if f.is_declaration:
                continue
            counts["functions"] += 1
            blocks = list(f.blocks)
            counts["blocks"] += len(blocks)
            interesting = []
            instructions = {}
            preds = defaultdict(list)
            for block in blocks:
                last = None
                for last in block.instructions:
                    counts["instructions"] += 1
                    op = last.opcode
                    instructions[last] = last
                    if op not in DIVS:
                        continue
                    counts["sites"] += 1
                    width = str(last.type)
                    widths[width] += 1
                    _, d = last.operands
                    if d.value_kind.name == "constant_int":
                        counts["literal"] += 1
                        if d.get_constant_value() != 0:
                            counts["constant_proved"] += 1
                    elif width in ("i32", "i64"):
                        counts["modeled_variable_" + width] += 1
                        interesting.append((block, op, d))
                if last is None:
                    continue
                operands = list(last.operands)
                edges = [x for x in operands if x.value_kind.name == "basic_block"]
                counts["edges"] += len(edges)
                if last.opcode == "br" and len(operands) == 3:
                    # LLVM C API order is condition, false destination, true destination.
                    for truth, dest in enumerate(operands[1:]):
                        preds[dest].append((block, operands[0], bool(truth)))
                else:
                    for dest in edges:
                        preds[dest].append((block, None, False))
            if not interesting:
                continue
            part = Slice(g, instructions, preds)
            for block, op, d in interesting:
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
                g.checks.append(Check("zero", path, op, g.one, value, 0, 0, "", ""))
    return g, counts, widths


def cover(modules, delta="1e-12", mode="adaptive", term_budget=200000, use_residues=True):
    start = perf_counter()
    data = ingest(modules)
    result = certify(data, delta, mode, term_budget, use_residues)
    result["total_ms"] = round((perf_counter() - start) * 1000, 3)
    result["extract_ms"] = round(result["total_ms"] - result["proof_ms"], 3)
    return result


def certify(data, delta="1e-12", mode="adaptive", term_budget=200000, use_residues=True):
    if mode not in ("adaptive", "exact") or not 0 <= term_budget <= 2_000_000:
        raise Unknown("expected adaptive or exact proof mode")
    target = probability(delta)
    budget = target / 2
    g, counts, widths = data
    built = perf_counter()
    attempted = set()
    exact = mode == "exact"
    solved, pit = screen(g, budget, exact, term_budget, attempted=attempted)
    residual = {}
    if use_residues:
        residual = residues(g, solved, budget, exact, term_budget, attempted=attempted)
    routes = Counter(solved.values())
    if counts["literal_arms"]:
        routes["literal-arms"] = counts["literal_arms"]
    randomized = sum(v for k, v in routes.items() if k.startswith("pit-"))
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
