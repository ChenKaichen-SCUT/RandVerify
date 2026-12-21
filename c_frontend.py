"""Static lowering over explicit C translation units and finite local objects."""

import re
from dataclasses import dataclass, replace

from pycparser import c_ast as C
from pycparser import c_generator

import c_induct
from c_ir import MASK, MAX, Check, Graph, Value
from c_objects import Objects, Pointer, cast, isarray, scalar
from c_units import NONDET, Units, reject
from frontend import Unknown


@dataclass
class State:
    env: dict
    path: tuple
    signal: str = ""
    value: object = None


class Frontend(Units, Objects):
    def __init__(
        self,
        source,
        entry="main",
        unwind=8,
        defines=(),
        loops="bounded",
        infer=True,
        *,
        relations=True,
        ri=None,
        reach=False,
        summaries=None,
    ):
        self.loops = loops
        self.infer = infer
        self.relations = relations
        self.ri = ri
        self.reach = reach
        self.summaries = summaries
        self.induction = []
        if type(unwind) != int or not 0 <= unwind <= 128:
            raise Unknown("unwind must be in 0..128")
        if not all(re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", x) for x in defines):
            raise Unknown("invalid presence flag")
        self.g = Graph()
        self.unwind = unwind
        self.steps = 0
        self.stack = []
        self.functions = {}
        self.declarations = {}
        self.used = set()
        self.serial = 0
        self.link(source, defines)
        if self.summaries is not None:
            self.summaries.plan(self)
        if entry not in self.functions:
            raise Unknown(f"missing entry {entry}")
        argv = [self.input_object(key, kind) for key, kind in self.declarations[entry][1]]
        self.call(entry, argv, ())

    def tick(self, n):
        self.steps += 1
        if self.steps > 200000:
            reject(n, "symbolic evaluation budget exceeded")

    def check(self, kind, path, op, a, b, n):
        if path is None:
            return
        if len(self.g.checks) >= 20000:
            reject(n, "obligation budget")
        divisor = None
        if kind == "zero":
            rhs = n.rvalue if isinstance(n, C.Assignment) else n.right
            divisor = c_generator.CGenerator().visit(rhs)[:240]
        self.g.checks.append(
            Check(
                kind,
                path,
                op,
                a,
                b,
                n.coord.line,
                n.coord.column,
                self.stack[-1],
                divisor,
                n.coord.file,
            )
        )

    def call(self, name, args, path, caller=None):
        g = self.g
        if self.stack and name not in self.units[self.origins[self.stack[-1]]]:
            raise Unknown(f"undeclared function {name} in calling translation unit")
        if name not in self.declarations:
            raise Unknown(f"unknown function {name}")
        ret, params = self.declarations[name]
        if len(params) != len(args):
            raise Unknown(f"arity mismatch calling {name}")
        if name in NONDET:
            if params or ret != NONDET[name]:
                raise Unknown("bad nondeterministic input declaration")
            self.serial += 1
            return cast(g, g.var(f"{name}#{self.serial}", ret), ret)
        if name not in self.functions or name in self.stack or len(self.stack) >= 32:
            raise Unknown(f"unresolved, recursive or deep call to {name}")
        if path is None:
            return Value(g.zero, ret)
        self.used.add(name)
        if self.stack and self.summaries is not None and name in self.summaries.names:
            return self.summaries.apply(self, name, args, path)
        self.stack.append(name)
        env = {
            key: self.bind(arg, kind, caller) for (key, kind), arg in zip(params, args, strict=True)
        }
        states = self.run(self.functions[name].body, State(env, path))
        self.stack.pop()
        result = g.zero
        for s in reversed(states):
            if s.signal == "return":
                val = cast(g, s.value, ret).ref
            elif name == "main" and not s.signal:
                val = g.zero
            else:
                raise Unknown(f"missing return or misplaced loop control in {name}")
            result = (
                g.node("?", g.condition(s.path[len(path) :]), val, result)
                if len(states) > 1
                else val
            )
        return Value(result, ret)

    def binary(self, n, op, x, y, path):
        g = self.g
        scalar(x)
        scalar(y)
        typ = "u" if "u" in (x.kind, y.kind) else "s"
        a, b = x.ref, y.ref
        if op in ("/", "%"):
            self.check("zero", path, op, a, b, n)
        if typ == "s" and op in ("+", "-", "*", "/", "%"):
            self.check("overflow", path, op, a, b, n)
        if op in ("<", ">", "<=", ">=", "/", "%"):
            node = g.node(typ + op, a, b)
        elif op in ("+", "-", "*", "&", "|", "^", "==", "!=", "&&", "||"):
            node = g.node(op, a, b)
        else:
            reject(n, f"unsupported operator {op}")
        return Value(node, "s" if op in ("==", "!=", "&&", "||", "<", "<=", ">", ">=") else typ)

    def eval(self, n, s):
        self.tick(n)
        g = self.g
        if isinstance(n, C.ID):
            val = s.env.get(n.name)
            if val is None:
                reject(n, f"undeclared variable {n.name}")
            if isarray(val):
                return Pointer(("ptr", val.kind[1]), n.name)
            if isinstance(val, Value):
                scalar(val)
            return val
        if isinstance(n, (C.StructRef, C.ArrayRef)) or (isinstance(n, C.UnaryOp) and n.op == "*"):
            value = self.locate(n, s)[2]
            if isinstance(value, Value):
                scalar(value)
            return value
        if isinstance(n, C.Constant):
            token = n.value
            if not re.fullmatch(r"(?:0[xX][a-fA-F0-9]+|0[0-7]*|[1-9][0-9]*)[uU]?", token):
                reject(n, "expected a 32-bit integer literal")
            u = token[-1] in "uU"
            raw = token.rstrip("uU")
            base = 16 if raw.lower().startswith("0x") else 8 if raw.startswith("0") else 10
            v = int(raw, base)
            if v > MASK or (not u and base == 10 and v > MAX):
                reject(n, "literal requires a wider C type")
            return Value(g.num(v), "u" if u or v > MAX else "s")
        if isinstance(n, C.Cast):
            return cast(g, self.eval(n.expr, s), self.ctype(n.to_type.type))
        if isinstance(n, C.UnaryOp):
            if n.op == "&":
                return self.address(n.expr, s)
            x = scalar(self.eval(n.expr, s))
            if x.kind not in ("u", "s"):
                x = Value(x.ref, "s")
            if n.op == "+":
                return x
            if n.op == "-":
                return self.binary(n, "-", Value(g.zero, "s"), x, s.path)
            if n.op in ("!", "~"):
                return Value(g.node(n.op, x.ref), "s" if n.op == "!" else x.kind)
            reject(n, "unsupported unary operator or side effect in expression")
        if isinstance(n, C.BinaryOp):
            x = scalar(self.eval(n.left, s))
            if (
                x.kind == "u"
                and n.op in ("<", ">", "==", "!=", "<=", ">=")
                and isinstance(n.right, C.Constant)
                and re.fullmatch("[1-9][0-9]+", n.right.value)
                and MAX < int(n.right.value) <= MASK
            ):
                # Comparing an unsigned word against this positive wider
                # decimal literal is equivalent to an unsigned comparison.
                return self.binary(n, n.op, x, Value(g.num(int(n.right.value)), "u"), s.path)
            path = s.path
            if n.op in ("&&", "||"):
                path = g.guard(path, x.ref, n.op == "&&")
            y = self.eval(n.right, replace(s, path=path))
            return self.binary(n, n.op, x, y, s.path)
        if isinstance(n, C.TernaryOp):
            cond = scalar(self.eval(n.cond, s)).ref
            a = self.eval(n.iftrue, replace(s, path=g.guard(s.path, cond, True)))
            b = self.eval(n.iffalse, replace(s, path=g.guard(s.path, cond, False)))
            return Value(
                g.node("?", cond, scalar(a).ref, scalar(b).ref),
                "u" if "u" in (a.kind, b.kind) else "s",
            )
        if isinstance(n, C.FuncCall) and isinstance(n.name, C.ID):
            if n.name.name in s.env:
                reject(n, "indirect or shadowed call")
            args = [self.eval(x, s) for x in n.args.exprs] if n.args else []
            return self.call(n.name.name, args, s.path, s)
        reject(n, f"unsupported expression {type(n).__name__}")

    def block(self, items, s, loop):
        names = tuple(s.env)
        states = [replace(s, env=s.env.copy())]
        for item in items:
            states = [t for r in states for t in (self.run(item, r, loop) if not r.signal else [r])]
            if len(states) > 2048:
                reject(item, "path budget exceeded")
        return [replace(t, env={k: t.env[k] for k in names}) for t in states]

    def run(self, n, s, loop=False):
        self.tick(n)
        if n is None or isinstance(n, C.EmptyStatement):
            return [s]
        if isinstance(n, C.Compound):
            return self.block(n.block_items or [], s, loop)
        if self.reach and isinstance(n, C.FuncCall):
            from c_reach import check_call

            if check_call(self, n, s):
                return [s]
        if isinstance(n, C.Decl):
            if not n.name and isinstance(n.type, C.Struct):
                self.ctype(n.type)
                return [s]
            if n.storage or n.quals or not n.name or n.name in s.env or n.name in self.declarations:
                reject(n, "unsupported local declaration or shadowing")
            t = self.ctype(n.type)
            s.env[n.name] = Value(None, t)
            s.env[n.name] = self.initialize(t, n.init, s)
        elif isinstance(n, C.DeclList):
            for decl in n.decls:
                self.run(decl, s, loop)
        elif isinstance(n, C.Assignment):
            loc = self.locate(n.lvalue, s)
            rhs = self.eval(n.rvalue, s)
            if n.op != "=":
                rhs = self.binary(n, n.op[:-1], loc[2], rhs, s.path)
            self.store(loc, rhs, s)
        elif isinstance(n, C.UnaryOp) and n.op in ("++", "--", "p++", "p--"):
            loc = self.locate(n.expr, s)
            self.store(loc, self.binary(n, n.op[-1], loc[2], Value(self.g.one, "s"), s.path), s)
        elif isinstance(n, C.Switch):
            return self.switch(n, s)
        elif isinstance(n, C.DoWhile):
            out = []
            for t in self.run(n.stmt, s, True):
                if t.signal in ("return", "break"):
                    out.append(t if t.signal == "return" else replace(t, signal=""))
                else:
                    out.extend(
                        self.loop(C.While(n.cond, n.stmt, coord=n.coord), replace(t, signal=""))
                    )
            return out
        elif isinstance(n, C.Return) and n.expr is not None:
            return [replace(s, signal="return", value=self.eval(n.expr, s))]
        elif isinstance(n, C.If):
            ref = scalar(self.eval(n.cond, s)).ref
            out = []
            for truth, branch in [(True, n.iftrue), (False, n.iffalse)]:
                path = self.g.guard(s.path, ref, truth)
                if path is not None:
                    out.extend(self.run(branch, State(s.env.copy(), path), loop))
            return out
        elif isinstance(n, (C.For, C.While)):
            return self.loop(n, s)
        elif loop and isinstance(n, (C.Break, C.Continue)):
            return [replace(s, signal="break" if isinstance(n, C.Break) else "continue")]
        elif isinstance(n, (C.FuncCall, C.BinaryOp, C.Cast)):
            self.eval(n, s)
        else:
            reject(n, f"unsupported statement {type(n).__name__}")
        return [s]

    def switch(self, n, s):
        g = self.g
        cond = scalar(self.eval(n.cond, s)).ref
        if not isinstance(n.stmt, C.Compound):
            reject(n, "expected switch block")
        blocks = n.stmt.block_items or []
        rest = s.path
        branches = []
        default = None
        for pos, case in enumerate(blocks):
            if any(isinstance(t, C.Decl) for t in getattr(case, "stmts", []) or []):
                reject(case, "use a nested scope for switch locals")
            if isinstance(case, C.Default) and default is None:
                default = pos
            elif isinstance(case, C.Case) and isinstance(case.expr, C.Constant):
                tag = self.eval(case.expr, s).ref
                bit = g.node("==", cond, tag)
                branches.append((pos, g.guard(rest, bit, True)))
                rest = g.guard(rest, bit, False)
            else:
                reject(case, "expected constant case labels")
        branches.append((default, rest))
        out = []
        for start, path in branches:
            if path is None:
                continue
            st = State(s.env.copy(), path)
            if start is None:
                out.append(st)
                continue
            items = [v for b in blocks[start:] for v in (b.stmts or [])]
            for t in self.block(items, st, True):
                out.append(replace(t, signal="") if t.signal == "break" else t)
        return out

    def loop(self, n, s):
        if c_induct.eligible(self, n, s):
            return c_induct.lower(self, n, s)
        names = tuple(s.env)
        isfor = isinstance(n, C.For)
        active = [replace(s, env=s.env.copy())]
        if isfor:
            active = self.run(n.init, active[0])
        out = []
        for depth in range(self.unwind + 1):
            next_ = []
            for head in active:
                ref = scalar(self.eval(n.cond, head)).ref if n.cond is not None else self.g.one
                leave = self.g.guard(head.path, ref, False)
                if leave is not None:
                    out.append(State(head.env.copy(), leave))
                enter = self.g.guard(head.path, ref, True)
                if enter is None:
                    continue
                if depth == self.unwind:
                    self.check("unwind", enter, "loop", ref, ref, n)
                    continue
                for item in self.run(n.stmt, State(head.env.copy(), enter), True):
                    if item.signal in ("return", "break"):
                        out.append(item if item.signal == "return" else replace(item, signal=""))
                    else:
                        item = replace(item, signal="")
                        next_.extend(self.run(n.next, item) if isfor else [item])
            if len(out) + len(next_) > 2048:
                reject(n, "loop path budget")
            active = next_
            if not active:
                break
        return [replace(t, env={k: t.env[k] for k in names}) for t in out]
