"""Closed C translation units, explicit local headers and fixed-width integer types."""

import re

from pycparser import c_ast as C
from pycparser import c_parser
from pycparser.c_parser import ParseError

from frontend import Unknown

NONDET = {
    "nondet_int": "s",
    "nondet_uint": "u",
    "__VERIFIER_nondet_int": "s",
    "__VERIFIER_nondet_uint": "u",
    "__VERIFIER_nondet_uchar": "u8",
    "__VERIFIER_nondet_ushort": "u16",
}


class Preprocessed(dict):
    """C translation units already preprocessed and type checked by Clang."""


STDINT = """
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""


def reject(n, reason):
    raise Unknown(f"line {getattr(getattr(n, 'coord', None), 'line', '?')}: {reason}")


def load_units(paths):
    sources = {}
    for path in paths:
        if path.name in sources:
            raise Unknown("duplicate source basename")
        sources[path.name] = path.read_text(encoding="utf-8-sig")
    return sources


def preprocess(name, sources, defined, active, once):
    if name in once:
        return ""
    if name in active or name not in sources or len(active) > 16:
        raise Unknown(f"missing or recursive include {name}")
    source = sources[name]
    if "??" in source or "\\\n" in source or "\\\r" in source:
        reason = "potential trigraph" if "??" in source else "line continuation"
        raise Unknown(f"{name}: unsupported {reason}")

    def spaces(m):
        return re.sub(r"[^\n]", " ", m.group())

    text = re.sub(r"/\*.*?\*/|//[^\n]*", spaces, source, flags=re.DOTALL)
    if any(x in text for x in ("/*", "*/", "\\", "'", "%:", "<:", ":>", "<%", "%>")):
        raise Unknown("unsupported escapes, character literals or digraphs")
    out, stack, on = [f'#line 1 "{name}"'], [], True
    for index, line in enumerate(text.split("\n"), 1):
        if not line.lstrip().startswith("#"):
            if on and (
                '"' in line or any(re.search(r"\b" + re.escape(s) + r"\b", line) for s in defined)
            ):
                raise Unknown("string literal or macro used as a value")
            out.append(line if on else "")
            continue
        body = line.lstrip()[1:].strip()
        cmd = body.split()
        if len(cmd) == 2 and cmd[0] in ("ifdef", "ifndef") and cmd[1].isidentifier():
            # Only user presence flags and local include guards have a known
            # value. The typedef shim does not install a compiler's macros.
            flag = cmd[1]
            if re.match(r"_(?:_|[A-Z])", flag) or (
                "<stdint.h>" in once
                and re.fullmatch(
                    r"(?:U?INT\w*|PTRDIFF|SIG_ATOMIC|SIZE|WCHAR|WINT)_(?:MIN|MAX|C|WIDTH)",
                    flag,
                )
            ):
                raise Unknown(f"unmodeled predefined macro {flag}")
            stack.append((on, False))
            on = on and ((flag in defined) == (cmd[0] == "ifdef"))
        elif cmd == ["else"] and stack and not stack[-1][1]:
            prev, _ = stack[-1]
            stack[-1] = (prev, True)
            on = prev and not on
        elif cmd == ["endif"] and stack:
            on, _ = stack.pop()
        elif cmd and cmd[0] in (
            "if",
            "elif",
            "elifdef",
            "elifndef",
            "else",
            "ifdef",
            "ifndef",
            "endif",
        ):
            raise Unknown(f"unsupported conditional in {name}:{index}")
        elif not on:
            pass
        elif cmd == ["pragma", "once"]:
            once.add(name)
        elif len(cmd) == 2 and cmd[0] == "define" and cmd[1].isidentifier():
            defined.add(cmd[1])
        elif re.fullmatch(r'include\s+(?:<stdint\.h>|"[\w.-]+\.h")', body):
            if body.endswith("<stdint.h>"):
                included = "" if "<stdint.h>" in once else STDINT
                once.add("<stdint.h>")
            else:
                included = preprocess(body.split('"')[1], sources, defined, active | {name}, once)
            out.extend([included, f'#line {index + 1} "{name}"'])
            continue
        else:
            raise Unknown(f"unsupported directive in {name}:{index}")
        out.append("")
    if stack:
        raise Unknown("unterminated conditional")
    return "\n".join(out)


class Units:
    def ctype(self, t, alias=None):
        if isinstance(t, C.PtrDecl):
            if t.quals:
                reject(t, "qualified pointer")
            return ("ptr", self.ctype(t.type))
        if isinstance(t, C.ArrayDecl):
            if not isinstance(t.dim, C.Constant) or not re.fullmatch(
                r"[1-9][0-9]*[uU]?", t.dim.value
            ):
                reject(t, "expected a positive decimal array length")
            size = int(t.dim.value.rstrip("uU"))
            if size > 128:
                reject(t, "array length limit is 128")
            return ("array", self.ctype(t.type), size)
        if isinstance(t, C.TypeDecl):
            if set(t.quals) - {"const"}:
                reject(t, "volatile and atomic objects are unsupported")
            t = t.type
        if isinstance(t, C.Struct):
            key = ("record", t.name or alias)
            if not key[1]:
                reject(t, "expected named struct or typedef")
            if t.decls is not None:
                fields = {}
                for f in t.decls:
                    if not f.name or f.bitsize is not None or f.name in fields or f.quals:
                        reject(f, "unsupported field")
                    typ = self.ctype(f.type)
                    if isinstance(typ, tuple) and typ[0] == "ptr":
                        reject(f, "pointer field")
                    fields[f.name] = typ
                if key in self.records and list(fields.items()) != list(self.records[key].items()):
                    reject(t, "inconsistent struct declarations")
                self.records[key] = fields
            if key not in self.records:
                reject(t, "incomplete struct")
            return key
        if not isinstance(t, C.IdentifierType):
            reject(t, "unsupported type")
        if len(t.names) == 1 and t.names[0] in self.typedefs:
            v = self.typedefs[t.names[0]]
            if v is None and not alias:
                reject(t, "wide type is not modeled")
            return v
        names = set(t.names)
        if alias and "long" in names and names <= {"long", "signed", "unsigned", "int"}:
            return None
        if not names or names - {"int", "unsigned", "signed", "short", "char"}:
            reject(t, "expected standard integer up to 32 bits")
        if names == {"char"}:
            reject(t, "declare signedness of char")
        sign = "u" if "unsigned" in names else "s"
        return sign + ("8" if "char" in names else "16" if "short" in names else "")

    def signature(self, decl, definition):
        t = decl.type
        if (
            not isinstance(t, C.FuncDecl)
            or (t.args is None and not definition)
            or decl.quals
            or set(decl.storage) - {"static", "extern"}
            or decl.funcspec
        ):
            reject(decl, "expected explicit signature, no globals")
        params = t.args.params if t.args else []
        if len(params) == 1 and isinstance(params[0], C.Typename):
            p = params[0].type
            if (
                isinstance(p, C.TypeDecl)
                and isinstance(p.type, C.IdentifierType)
                and p.type.names == ["void"]
            ):
                params = []
        args = []
        for i, p in enumerate(params):
            if (
                not isinstance(p, (C.Typename, C.Decl))
                or getattr(p, "storage", ())
                or (definition and not p.name)
            ):
                reject(p, "invalid formal parameter")
            if isinstance(p.type, C.ArrayDecl):
                # Parameter adjustment must never erase evaluation of a VLA
                # bound, which can itself contain a division.
                if p.type.dim_quals or (
                    p.type.dim is not None
                    and (
                        not isinstance(p.type.dim, C.Constant)
                        or not re.fullmatch(r"[1-9][0-9]*[uU]?", p.type.dim.value)
                    )
                ):
                    reject(p, "expected [] or a fixed positive array parameter bound")
                typ = ("ptr", self.ctype(p.type.type))
            else:
                typ = self.ctype(p.type)
            args.append((p.name or f"@{i}", typ))
        if len({k for k, _ in args}) != len(args):
            reject(t, "duplicate parameter")
        ret = self.ctype(t.type)
        if not isinstance(ret, str):
            reject(t, "functions must return an integer")
        return ret, args

    def link(self, source, defines):
        if isinstance(source, str):
            source = {"input.c": source}
        if not isinstance(source, dict) or any(
            not isinstance(k, str)
            or not re.fullmatch(r"[\w.-]+[.][ch]", k)
            or not isinstance(v, str)
            for k, v in source.items()
        ):
            raise Unknown("supply C files and local headers by basename")
        if sum(len(v) for v in source.values()) > 2000000:
            raise Unknown("source size limit")
        self.functions, self.declarations, self.records, self.typedefs = {}, {}, {}, {}
        self.units, self.origins = {}, {}
        static = set()
        for name in source:
            if not name.endswith(".c"):
                continue
            text = (
                source[name]
                if isinstance(source, Preprocessed)
                else preprocess(name, source, set(defines), set(), set())
            )
            if len(text) > 4000000:
                raise Unknown("preprocessed source too large")
            try:
                ast = c_parser.CParser().parse(text, filename=name)
            except ParseError as exc:
                raise Unknown(str(exc)) from exc
            declared = set()
            if getattr(self, "reach", False):
                from c_reach import validate_harness

                self.assert_wrapper = validate_harness(ast)
            self.units[name] = declared
            for ext in ast.ext:
                if isinstance(ext, C.Typedef):
                    typ = self.ctype(ext.type, ext.name)
                    if ext.name in self.typedefs and self.typedefs[ext.name] != typ:
                        reject(ext, "conflicting typedefs")
                    self.typedefs[ext.name] = typ
                    continue
                if isinstance(ext, C.Decl) and isinstance(ext.type, C.Struct) and not ext.name:
                    self.ctype(ext.type)
                    continue
                definition = isinstance(ext, C.FuncDef)
                if definition:
                    decl = ext.decl
                    if ext.param_decls or decl.name in NONDET or decl.name in self.functions:
                        reject(ext, "duplicate or unsupported definition")
                    self.functions[decl.name] = ext
                    self.origins[decl.name] = name
                elif isinstance(ext, C.Decl):
                    decl = ext
                else:
                    reject(ext, "unsupported top-level construct")
                key = decl.name
                if key in NONDET and isinstance(decl.type, C.FuncDecl) and decl.type.args is None:
                    decl.type.args = C.ParamList([])
                sig = self.signature(decl, definition)
                if "static" in decl.storage:
                    static.add(key)
                declared.add(key)
                if key in self.declarations:
                    old = self.declarations[key]
                    if sig[0] != old[0] or [v for _, v in sig[1]] != [v for _, v in old[1]]:
                        reject(decl, "conflicting declaration")
                if definition or key not in self.declarations:
                    self.declarations[key] = sig
        if any(sum(key in d for d in self.units.values()) > 1 for key in static):
            raise Unknown("static symbol shared across translation units")
