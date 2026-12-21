"""Numerical prefix contracts and independent controls."""

from bench_c import ROOT


def fixture():
    return {
        n: (ROOT / "examples" / "c" / "m47" / n).read_text(encoding="utf8")
        for n in ("driver.c", "service.c")
    }


def family(n, broken=False):
    lines = [
        """extern unsigned short read_word(void);
static unsigned long total(unsigned long left,unsigned long right) {
    return left+2UL*right;
}
unsigned long prefixes(void) {
    unsigned long l=0,r=0,s=0,t=0,out=0;"""
    ]
    for i in range(n):
        lines.append("    t=read_word();")
        lines.append("    r+=t; s+=2*t;" if i % 2 else "    l+=t; s+=t;")
        args = "l-t,r" if broken and i == n // 2 else "l,r"
        lines.append(f"    if(s>0) out+=19UL/total({args});")
    lines.extend(["    return out;", "}", ""])
    return {"prefixes.c": "\n".join(lines)}


def matrix(k, width, broken=False):
    """k disjoint guarded forms, all ordered pair queries share one premise matrix."""
    if not (2 <= k <= 24 and 2 <= width <= 64):
        raise ValueError("matrix dimensions")
    lines = [
        """extern unsigned short read_word(void);
static unsigned long total(unsigned long left,unsigned long right) {
    return left+2UL*right;
}
unsigned long pairs(void) {
    unsigned long t=0,out=0;"""
    ]
    for j in range(k):
        lines.append(f"    unsigned long l{j}=0,r{j}=0,s{j}=0;")
        for i in range(width):
            lines.append("    t=read_word();")
            lines.append(f"    r{j}+=t; s{j}+=2*t;" if i % 2 else f"    l{j}+=t; s{j}+=t;")
    lines.append("    if (" + " && ".join(f"s{j}>0" for j in range(k)) + ") {")
    for i in range(k):
        for j in range(k):
            if i != j:
                op = "-" if broken and (i, j) == (0, 1) else "+"
                lines.append(f"        out+=19UL/total(l{i}{op}2*l{j},r{i}{op}2*r{j});")
    lines.extend(["    }", "    return out;", "}", ""])
    return {"pairs.c": "\n".join(lines)}
