"""Exact bit-vector obligations. A reported counterexample must survive a second evaluator."""

from c_ir import MIN
from frontend import Unknown


class Solver:
    def __init__(self, g, timeout_ms):
        import z3

        self.z = z3
        self.g = g
        self.values = {}
        self.timeout_ms = timeout_ms
        self.queries = 0

    def word(self, i):
        z = self.z
        todo = [i]
        while todo:
            j = todo[-1]
            if j in self.values:
                todo.pop()
                continue
            op, args = self.g.nodes[j]
            if op == "num":
                v = z.BitVecVal(args[0], 32)
            elif op == "var":
                v = z.BitVec("input_" + str(j), 32)
            else:
                missing = [n for n in args if n not in self.values]
                if missing:
                    todo.extend(missing)
                    continue
                v = self.apply(op, [self.values[n] for n in args])
            self.values[j] = v
            todo.pop()
        return self.values[i]

    def apply(self, op, args):
        z = self.z

        def flag(b):
            return z.If(b, z.BitVecVal(1, 32), z.BitVecVal(0, 32))

        a = args[0]
        if op == "!":
            return flag(a == 0)
        if op == "~":
            return ~a
        if op == "?":
            return z.If(a != 0, args[1], args[2])
        b = args[1]
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "&":
            return a & b
        if op == "|":
            return a | b
        if op == "^":
            return a ^ b
        if op == "s/":
            return a / b
        if op == "s%":
            return z.SRem(a, b)
        if op == "u/":
            return z.UDiv(a, b)
        if op == "u%":
            return z.URem(a, b)
        if op == "&&":
            return flag(z.And(a != 0, b != 0))
        if op == "||":
            return flag(z.Or(a != 0, b != 0))
        if op == "==":
            return flag(a == b)
        if op == "!=":
            return flag(a != b)
        if op == "s<":
            return flag(a < b)
        if op == "s>":
            return flag(a > b)
        if op == "s<=":
            return flag(a <= b)
        if op == "s>=":
            return flag(a >= b)
        if op == "u<":
            return flag(z.ULT(a, b))
        if op == "u>":
            return flag(z.UGT(a, b))
        if op == "u<=":
            return flag(z.ULE(a, b))
        if op == "u>=":
            return flag(z.UGE(a, b))
        raise Unknown(f"unsupported solver operator {op}")

    def bad(self, c):
        z = self.z
        path = [self.word(i) != 0 if truth else self.word(i) == 0 for i, truth in c.path]
        if c.kind == "zero":
            path.append(self.word(c.b) == 0)
        elif c.kind == "invariant":
            path.append(self.word(c.a) != self.word(c.b))
        elif c.kind == "overflow":
            a, b = self.word(c.a), self.word(c.b)
            if c.op in ("/", "%"):
                path.extend([a == MIN, b == -1])
            else:
                x, y = z.SignExt(32, a), z.SignExt(32, b)
                full = x + y if c.op == "+" else x - y if c.op == "-" else x * y
                path.append(full != z.SignExt(32, z.Extract(31, 0, full)))
        return z.And(*path) if path else z.BoolVal(True)

    def solve(self, k, target="zero"):
        z = self.z
        solver = z.Solver()
        solver.set(timeout=self.timeout_ms)
        solver.add(self.bad(self.g.checks[k]))
        for attempt in range(2):
            self.queries += 1
            decision = solver.check()
            if decision == z.unsat:
                return "proved", None
            if decision != z.sat:
                return "unknown", solver.reason_unknown()
            model = solver.model()
            data = {
                i: model.eval(self.word(i), model_completion=True).as_long() for i in self.g.inputs
            }
            first = self.g.replay(data)
            if first is None or first > k:
                raise Unknown("bit-vector witness not confirmed by independent replay")
            if first == k or self.g.checks[first].kind == target:
                return "witness", self.g.witness(first, data)
            if attempt == 0:
                # A previous signed UB or truncated loop cannot justify this alarm.
                solver.add(*(z.Not(self.bad(c)) for c in self.g.checks[:k]))
        return "unknown", "could not reproduce a defined prefix"
