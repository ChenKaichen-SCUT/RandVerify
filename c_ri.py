"""Propose simultaneous affine equations from static one-step symbolic transformers.

Field computations have no authority to establish a word-level property.
Only checked initiation and back edges allow the parameterization to be used.
"""

import secrets
from copy import copy
from dataclasses import replace

from pycparser import c_ast as C

from c_batch import cone
from c_ir import Value, signed
from frontend import Unknown

P = 2147483647


class Coordinates:
    """Discovery randomness only. Exact mode uses a fixed deterministic sequence."""

    def __init__(self, randomize):
        self.randomize = randomize
        self.state = 17

    def draw(self):
        if self.randomize:
            return secrets.randbelow(P)
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state % P


def center(v):
    return v if v <= P // 2 else v - P


def relations(names, observations, targets, min_terms=2):
    """RREF of [1 | state]. Each dependent column is expressed in pivot columns."""
    matrix = [list(row) for row in observations]
    pivots = []
    out = {}
    for j, key in enumerate([None, *names]):
        k = len(pivots)
        choice = next((i for i in range(k, len(matrix)) if matrix[i][j]), None)
        if choice is None:
            if key in targets:
                coeffs = {p: center(matrix[i][j]) for i, p in enumerate(pivots) if matrix[i][j]}
                const = coeffs.pop(None, 0)
                if len(coeffs) >= min_terms and all(abs(c) <= 1048576 for c in coeffs.values()):
                    out[key] = {"constant": const, "terms": coeffs}
            continue
        matrix[choice], matrix[k] = matrix[k], matrix[choice]
        inv = pow(matrix[k][j], -1, P)
        pivot = matrix[k] = [v * inv % P for v in matrix[k]]
        for i, row in enumerate(matrix):
            if i != k and row[j]:
                a = row[j]
                matrix[i] = [(x - a * y) % P for x, y in zip(row, pivot, strict=True)]
        pivots.append(key)
    return out


def rhs(g, model, refs):
    value = g.num(model["constant"])
    for name, coef in model["terms"].items():
        ref = refs[name]
        if abs(coef) != 1:
            ref = g.node("*", g.num(abs(coef)), ref)
        value = g.node("+" if coef > 0 else "-", value, ref)
    return value


def observe(g, graph, fixed, coords):
    env = {}
    for i, edges in graph.items():
        if edges:
            env[i] = sum(k * env[j] for j, k in edges) % P
        elif i in fixed:
            env[i] = fixed[i]
        else:
            c = g.literal(i)
            env[i] = coords.draw() if c is None else signed(c) % P
    return env


def project_return(g, inputs, result, randomize):
    """Fit a reusable scalar postcondition on formal arguments only."""
    if not 2 <= len(inputs) <= 24 or result is None:
        return None
    plan = cone(g, [*inputs, result])
    if len(plan) > 4096 or any(
        not e and g.literal(i) is None and i not in inputs for i, e in plan.items()
    ):
        return None
    coords = Coordinates(randomize)
    names = [g.inputs[i][0] for i in inputs]
    data = []
    for _ in range(len(inputs) + 4):
        values = observe(g, plan, {}, coords)
        data.append([1, *(values[i] for i in inputs), values[result]])
    return relations([*names, "@result"], data, {"@result"}).get("@result")


def transformer(f, loop, entry, names, changed):
    """Lower all continuing arms in isolation. The proof translation is rebuilt separately."""
    trial = copy(f)
    g = trial.g = copy(f.g)
    g.nodes, g.index, g.inputs, g.checks = f.g.nodes.copy(), f.g.index.copy(), f.g.inputs.copy(), []
    g.summary_sites = set()
    g.ri_active = False
    trial.stack, trial.used = f.stack.copy(), set()
    trial.records = f.records.copy()
    trial.induction, trial.summaries, trial.steps = [], None, 0
    trial.loops, trial.unwind = "bounded", 0
    env = entry.env.copy()
    for key in changed:
        env[key] = g.var("@trial." + key, env[key].kind)
    heads = {k: env[k].ref for k in changed}
    posts = []
    for st in trial.run(loop.stmt, replace(entry, env=env, path=()), True):
        if st.signal in ("break", "return"):
            continue
        st = replace(st, signal="")
        for nxt in trial.run(loop.next, st) if isinstance(loop, C.For) else [st]:
            posts.append(tuple(nxt.env[k].ref for k in names))
    return g, heads, list(dict.fromkeys(posts))


def images(g, names, heads, seeds, posts, randomize):
    """Mix all simultaneous back-edge images. Shared by source and LLVM discovery."""
    initial = cone(g, seeds)
    step = cone(g, (i for row in posts for i in row))
    if len(initial) + len(step) > 4096:
        raise Unknown("discovery graph budget")
    coords = Coordinates(randomize)
    points = []
    for _ in range(len(names) + 3):
        frozen = observe(g, initial, {}, coords)
        state = [frozen[i] for i in seeds]
        points.append([1, *state])
        for _ in range(min(6, len(names) + 1)):
            fixed = dict(frozen)
            fixed.update({heads[k]: x for k, x in zip(names, state, strict=True) if k in heads})
            values = observe(g, step, fixed, coords)
            arms = [[values[i] for i in row] for row in posts]
            points.extend([1, *arm] for arm in arms)
            state = arms[0]
            for arm in arms[1:]:
                a = coords.draw()
                state = [(x + a * (y - x)) % P for x, y in zip(state, arm, strict=True)]
    return points


def infer(f, loop, entry, changed):
    if not (f.infer and f.relations and f.ri and changed):
        return {}, {}
    if any(entry.env[k].kind not in ("u", "s") for k in changed):
        return {}, {}
    live = [
        k
        for k, v in entry.env.items()
        if isinstance(v, Value)
        and v.ref is not None
        and v.kind in ("u", "s")
        and (k in changed or f.g.literal(v.ref) is None)
    ]
    if len(live) < 3 or len(live) > 24 or len(f.g.nodes) > 30000:
        return {}, {}
    # Stable parameters first. Only a modified scalar may be a dependent column.
    names = sorted(live, key=lambda k: k in changed)
    try:
        g, heads, posts = transformer(f, loop, entry, names, changed)
        if not posts or len(posts) > 16 or any(c.kind == "unwind" for c in g.checks):
            return {}, {}
        seeds = [entry.env[k].ref for k in names]
        points = images(g, names, heads, seeds, posts, f.ri == "random")
        model = relations(names, points, changed)
        return model, {
            "method": f.ri,
            "variables": names,
            "images": len(posts),
            "observations": len(points),
            "equations": model,
        }
    except (
        Unknown,
        ValueError,
        TypeError,
        OSError,
        RecursionError,
        KeyError,
        OverflowError,
        AttributeError,
    ):
        return {}, {"skipped": "unsupported discovery transformer or random source"}
