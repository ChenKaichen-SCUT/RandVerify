"""Prove that each violation contains a cylinder. Derive hit probabilities and full covers."""

from dataclasses import dataclass
from itertools import product
from math import prod

from semantics410 import require

FAMILY_LIMIT = 64


@dataclass(frozen=True)
class Fact:
    lo: int
    hi: int
    deps: int = 0
    yes: tuple = ()
    no: tuple = ()


def num(lo, hi, deps):
    require(max(lo.bit_length(), hi.bit_length()) <= 4096, "arithmetic bit limit")
    return Fact(lo, hi, 0 if lo == hi else deps)


def flag(b):
    return Fact(int(b), int(b), 0, (0,) if b else (), () if b else (0,))


def logical(yes, no, deps):
    if not yes or not no:
        return flag(bool(yes))
    return Fact(0, 1, deps, yes, no)


def family(xs, mask):
    seen = set()
    for x in xs:
        seen.add(x)
        if len(seen) > FAMILY_LIMIT:
            # One superset is a valid support for every alternative.
            return (mask,)
    return tuple(sorted(seen))


def transfer(node, args):
    op = node.op
    if op == "!":
        (a,) = args
        return logical(a.no, a.yes, a.deps)
    if op == "?":
        cond, a, b = args
        if cond.lo:
            return a
        if not cond.hi:
            return b
        return num(min(a.lo, b.lo), max(a.hi, b.hi), cond.deps | a.deps | b.deps)
    a, b = args
    mask = a.deps | b.deps
    if op in ("&", "|"):
        u, v = (a.yes, b.yes) if op == "&" else (a.no, b.no)
        merged = family((x | y for x in u for y in v), mask)
        choices = family(a.no + b.no if op == "&" else a.yes + b.yes, mask)
        return logical(merged, choices, mask) if op == "&" else logical(choices, merged, mask)
    if op in ("<", "<=", "="):
        if node.args[0] == node.args[1]:
            return flag(op != "<")
        if op == "=":
            sure = a.lo == a.hi == b.lo == b.hi
            impossible = a.lo > b.hi or a.hi < b.lo
        elif op == "<":
            sure, impossible = a.hi < b.lo, a.lo >= b.hi
        else:
            sure, impossible = a.hi <= b.lo, a.lo > b.hi
        return (
            flag(sure) if sure else flag(False) if impossible else logical((mask,), (mask,), mask)
        )
    if op == "+":
        return num(a.lo + b.lo, a.hi + b.hi, mask)
    if op == "-":
        return num(a.lo - b.hi, a.hi - b.lo, mask)
    if op == "*":
        vals = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
        return num(min(vals), max(vals), mask)
    if op in ("min", "max"):
        fn = min if op == "min" else max
        return num(fn(a.lo, b.lo), fn(a.hi, b.hi), mask)
    if op == "^":
        require(min(a.lo, b.lo) >= 0, "XOR requires provably nonnegative operands")
        if a.lo == a.hi and b.lo == b.hi:
            return num(a.lo ^ b.lo, a.lo ^ b.lo, mask)
        return num(0, 2 ** max(a.hi, b.hi).bit_length() - 1, mask)
    require(op in ("//", "%") and b.lo == b.hi and b.lo > 0, "requires a fixed positive divisor")
    d = b.lo
    if op == "//":
        return num(a.lo // d, a.hi // d, mask)
    if a.lo // d == a.hi // d:
        return num(a.lo % d, a.hi % d, mask)
    return num(0, d - 1, mask)


def analyze(g, box):
    facts = []
    for node in g.nodes:
        if node in g.equality_axes:
            j = g.equality_axes[node]
            zero = g.box[j][0]
            lo, hi = box[j]
            mask = 1 << j
            f = flag(hi == zero) if lo > zero or hi == zero else logical((mask,), (mask,), mask)
        elif node.op == "var" and node.value in g.shifts:
            j = node.value
            i = g.shifts[j]
            base, end = g.box[j]
            width = end - base + 1
            lo = box[i][0] + box[j][0] - 2 * base
            hi = box[i][1] + box[j][1] - 2 * base
            mask = sum(1 << axis for axis in (i, j) if box[axis][0] != box[axis][1])
            # A wrapped interval can span both ends of the original domain.
            f = (
                num(base + lo % width, base + hi % width, mask)
                if lo // width == hi // width
                else num(base, end, mask)
            )
        elif node.op == "var":
            f = num(*box[node.value], 1 << node.value)
        elif node.op == "bool":
            f = flag(node.value)
        elif node.op == "int":
            f = num(node.value, node.value, 0)
        else:
            f = transfer(node, [facts[i] for i in node.args])
        facts.append(f)
    if g.range_check:
        ref, lo, hi = g.range_check
        require(
            lo <= facts[ref].lo <= facts[ref].hi <= hi, "unable to prove required output domain"
        )
    return facts[g.bad]


def partition(g, limit, blind=False):
    root = analyze(g, g.box)
    if blind:
        mask = (1 << len(g.box)) - 1
        return [(g.box, logical((mask,), (mask,), mask))]
    cells = [(g.box, root)]
    for axis, cut in sorted(g.cuts):
        for i in range(len(cells)):
            if len(cells) >= limit:
                return cells
            box, test = cells[i]
            lo, hi = box[axis]
            if test.lo == test.hi or not lo < cut <= hi:
                continue
            left = box[:axis] + ((lo, cut - 1),) + box[axis + 1 :]
            right = box[:axis] + ((cut, hi),) + box[axis + 1 :]
            cells[i] = (left, analyze(g, left))
            cells.append((right, analyze(g, right)))
    return cells


def axes(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask -= bit


@dataclass(frozen=True)
class Cover:
    box: tuple
    supports: tuple
    h: int
    colors: dict
    radices: tuple

    @property
    def cost(self):
        return prod(self.radices)

    def rows(self):
        # Called only after the budget check. A color appears at most once per support.
        for digits in product(*(range(x) for x in self.radices)):
            yield tuple(
                lo + digits[self.colors[i]] % (hi - lo + 1) if i in self.colors else lo
                for i, (lo, hi) in enumerate(self.box)
            )


def design(box, supports):
    widths = [hi - lo + 1 for lo, hi in box]
    conflicts = {}
    h = 1
    for s in supports:
        h = max(h, prod(widths[i] for i in axes(s)))
        for i in axes(s):
            conflicts[i] = conflicts.get(i, 0) | (s ^ (1 << i))
    colors = {}
    radices = []
    for i in sorted(conflicts, key=lambda i: (-conflicts[i].bit_count(), -widths[i], i)):
        forbidden = {colors[j] for j in axes(conflicts[i]) if j in colors}
        c = next(c for c in range(len(radices) + 1) if c not in forbidden)
        colors[i] = c
        if c == len(radices):
            radices.append(0)
        radices[c] = max(radices[c], widths[i])
    return Cover(box, supports, h, colors, tuple(radices))
