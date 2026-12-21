"""Static lowering of a closed, scalar C subset. Never invoke a preprocessor or target."""

import re
from dataclasses import dataclass, replace

from pycparser import c_ast as C
from pycparser import c_generator, c_parser
from pycparser.c_parser import ParseError

from c_ir import MASK, MAX, Check, Graph, Value
from frontend import Unknown

NONDET = {
    "nondet_int": "s",
    "nondet_uint": "u",
    "__VERIFIER_nondet_int": "s",
    "__VERIFIER_nondet_uint": "u",
}


def clean(source, defines):
    """Strip comments preserving locations. Only presence tests of externally defined flags."""
    if len(source) > 2_000_000 or "??" in source or "\\\n" in source or "\\\r" in source:
        raise Unknown("unsupported C translation phases or input too large")

    def spaces(m):
        return re.sub(r"[^\n]", " ", m.group(0))

    text = re.sub(r"/\*.*?\*/|//[^\n]*", spaces, source, flags=re.DOTALL)
    if any(x in text for x in ("/*", "*/", "\\", '"', "'", "%:", "<:", ":>", "<%", "%>")):
        raise Unknown("expected comment-free scalar C without strings, digraphs or escapes")
    out, stack, on = [], [], True
    for line in text.split("\n"):
        if not line.lstrip().startswith("#"):
            if on and any(re.search(r"\b" + re.escape(s) + r"\b", line) for s in defines):
                raise Unknown("defines can only be tested with #ifdef or #ifndef")
            out.append(line if on else "")
            continue
        cmd = line.lstrip()[1:].split()
        if len(cmd) == 2 and cmd[0] in ("ifdef", "ifndef") and cmd[1].isidentifier():
            stack.append((on, False))
            on = on and ((cmd[1] in defines) == (cmd[0] == "ifdef"))
        elif cmd == ["else"] and stack and not stack[-1][1]:
            prev, _ = stack[-1]
            stack[-1] = prev, True
            on = prev and not on
        elif cmd == ["endif"] and stack:
            on, _ = stack.pop()
        else:
            raise Unknown("only #ifdef, #ifndef, #else and #endif supported")
        out.append("")
    if stack:
        raise Unknown("unterminated conditional")
    return "\n".join(out)


def reject(n, reason):
    raise Unknown(f"line {getattr(getattr(n, 'coord', None), 'line', '?')}: {reason}")


def ctype(t):
    if not isinstance(t, C.TypeDecl) or not isinstance(t.type, C.IdentifierType) or t.quals:
        reject(t, "expected unqualified int or unsigned int")
    words = sorted(t.type.names)
    if words in (["int"], ["signed"], ["int", "signed"]):
        return "s"
    if words in (["unsigned"], ["int", "unsigned"]):
        return "u"
    reject(t, "unsupported type")


def signature(decl, definition):
    t = decl.type
    if (
        not isinstance(t, C.FuncDecl)
        or (t.args is None and not definition)
        or decl.quals
        or set(decl.storage) - {"static", "extern"}
        or decl.funcspec
    ):
        reject(decl, "expected an explicit scalar function signature, use (void) for no parameters")
    params = t.args.params if t.args else []
    if len(params) == 1 and isinstance(params[0], C.Typename):
        p = params[0].type
        if (
            isinstance(p, C.TypeDecl)
            and isinstance(p.type, C.IdentifierType)
            and p.type.names == ["void"]
        ):
            params = []
    if any(not isinstance(p, C.Decl) or p.storage or not p.name for p in params):
        reject(decl, "expected named scalar parameters")
    if len({p.name for p in params}) != len(params):
        reject(decl, "duplicate parameter")
    return ctype(t.type), [(p.name, ctype(p.type)) for p in params]


@dataclass
class State:
    env: dict
    path: tuple
    signal: str = ""
    value: object = None


class Frontend:
    def __init__(self, source, entry="main", unwind=8, defines=()):
        if type(unwind) != int or not 0 <= unwind <= 128:
            raise Unknown("unwind must be in 0..128")
        if not all(re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", x) for x in defines):
            raise Unknown("invalid presence flag")
        try:
            ast = c_parser.CParser().parse(clean(source, set(defines)))
        except ParseError as exc:
            raise Unknown(str(exc)) from exc
        self.g = Graph()
        self.unwind = unwind
        self.steps = 0
        self.stack = []
        self.functions = {}
        self.declarations = {}
        self.used = set()
        self.serial = 0
        for ext in ast.ext:
            if isinstance(ext, C.FuncDef):
                if ext.param_decls or ext.decl.name in NONDET or ext.decl.name in self.functions:
                    reject(ext, "duplicate, reserved or old-style definition")
                decl = ext.decl
                self.functions[decl.name] = ext
            elif isinstance(ext, C.Decl):
                decl = ext
            else:
                reject(ext, "no globals, typedefs or implicit declarations in this fragment")
            sig = signature(decl, isinstance(ext, C.FuncDef))
            if decl.name in self.declarations and self.declarations[decl.name] != sig:
                reject(decl, "conflicting declaration")
            self.declarations[decl.name] = sig
        if entry not in self.functions:
            raise Unknown(f"missing entry {entry}")
        argv = [self.g.var(key, kind) for key, kind in self.declarations[entry][1]]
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
            Check(kind, path, op, a, b, n.coord.line, n.coord.column, self.stack[-1], divisor)
        )

    def call(self, name, args, path):
        g = self.g
        if name not in self.declarations:
            raise Unknown(f"unknown function {name}")
        ret, params = self.declarations[name]
        if len(params) != len(args):
            raise Unknown(f"arity mismatch calling {name}")
        if name in NONDET:
            if params or ret != NONDET[name]:
                raise Unknown("bad nondeterministic input declaration")
            self.serial += 1
            return g.var(f"{name}#{self.serial}", ret)
        if name not in self.functions or name in self.stack or len(self.stack) >= 32:
            raise Unknown(f"unresolved, recursive or deep call to {name}")
        if path is None:
            return Value(g.zero, ret)
        self.used.add(name)
        self.stack.append(name)
        env = {key: Value(arg.ref, kind) for (key, kind), arg in zip(params, args)}
        states = self.run(self.functions[name].body, State(env, path))
        self.stack.pop()
        result = g.zero
        for s in reversed(states):
            if s.signal == "return":
                val = s.value.ref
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
            if val is None or val.ref is None:
                reject(n, f"undeclared or uninitialized {n.name}")
            return val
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
            return Value(self.eval(n.expr, s).ref, ctype(n.to_type.type))
        if isinstance(n, C.UnaryOp):
            x = self.eval(n.expr, s)
            if n.op == "+":
                return x
            if n.op == "-":
                return self.binary(n, "-", Value(g.zero, "s"), x, s.path)
            if n.op in ("!", "~"):
                return Value(g.node(n.op, x.ref), "s" if n.op == "!" else x.kind)
            reject(n, "unsupported unary operator or side effect in expression")
        if isinstance(n, C.BinaryOp):
            x = self.eval(n.left, s)
            path = s.path
            if n.op in ("&&", "||"):
                path = g.guard(path, x.ref, n.op == "&&")
            y = self.eval(n.right, replace(s, path=path))
            return self.binary(n, n.op, x, y, s.path)
        if isinstance(n, C.TernaryOp):
            cond = self.eval(n.cond, s).ref
            a = self.eval(n.iftrue, replace(s, path=g.guard(s.path, cond, True)))
            b = self.eval(n.iffalse, replace(s, path=g.guard(s.path, cond, False)))
            return Value(g.node("?", cond, a.ref, b.ref), "u" if "u" in (a.kind, b.kind) else "s")
        if isinstance(n, C.FuncCall) and isinstance(n.name, C.ID):
            if n.name.name in s.env:
                reject(n, "indirect or shadowed call")
            args = [self.eval(x, s) for x in n.args.exprs] if n.args else []
            return self.call(n.name.name, args, s.path)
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
        if isinstance(n, C.Decl):
            if n.storage or n.quals or not n.name or n.name in s.env or n.name in self.declarations:
                reject(n, "unsupported local declaration or shadowing")
            t = ctype(n.type)
            s.env[n.name] = Value(None, t)
            if n.init is not None:
                s.env[n.name] = Value(self.eval(n.init, s).ref, t)
        elif isinstance(n, C.DeclList):
            for decl in n.decls:
                self.run(decl, s, loop)
        elif isinstance(n, C.Assignment) and isinstance(n.lvalue, C.ID):
            name = n.lvalue.name
            if name not in s.env:
                reject(n, "assignment to unknown variable")
            rhs = self.eval(n.rvalue, s)
            if n.op != "=":
                rhs = self.binary(n, n.op[:-1], self.eval(n.lvalue, s), rhs, s.path)
            s.env[name] = Value(rhs.ref, s.env[name].kind)
        elif (
            isinstance(n, C.UnaryOp)
            and n.op in ("++", "--", "p++", "p--")
            and isinstance(n.expr, C.ID)
        ):
            val = self.eval(n.expr, s)
            s.env[n.expr.name] = self.binary(n, n.op[-1], val, Value(self.g.one, "s"), s.path)
        elif isinstance(n, C.Return) and n.expr is not None:
            return [replace(s, signal="return", value=self.eval(n.expr, s))]
        elif isinstance(n, C.If):
            ref = self.eval(n.cond, s).ref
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

    def loop(self, n, s):
        names = tuple(s.env)
        isfor = isinstance(n, C.For)
        active = [replace(s, env=s.env.copy())]
        if isfor:
            active = self.run(n.init, active[0])
        out = []
        for depth in range(self.unwind + 1):
            next_ = []
            for head in active:
                ref = self.eval(n.cond, head).ref if n.cond is not None else self.g.one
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
