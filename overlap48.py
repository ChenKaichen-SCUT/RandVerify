"""Shared sums with changing cuts and integer scales on the same concrete inputs."""


def overlap(n, broken=False):
    if not 8 <= n <= 1024 or n % 4:
        raise ValueError("use a multiple of four from 8 to 1024")
    program = [
        "extern unsigned short read_word(void);",
        "unsigned long cuts(void) {",
        "  unsigned long out=0;",
    ]
    for i in range(n):
        program.append(f"  unsigned long x{i}=read_word();")

    # Fixed blocks bound the expression depth presented to the LLVM lifter.
    def sums(order, prefix, weighted):
        partial = "0UL"
        for i in range(0, n, 32):
            block = order[i : i + 32]
            for j, k in enumerate(block):
                prev = f"b{prefix}{block[j - 1]}" if j else "0UL"
                term = f"{2 + k % 2}UL*x{k}" if weighted else f"x{k}"
                program.append(f"  unsigned long b{prefix}{k}={prev}+{term};")
                program.append(f"  unsigned long {prefix}{k}={partial}+b{prefix}{k};")
            partial = f"{prefix}{block[-1]}"

    for p, q, weighted in (("p", "q", False), ("u", "v", True)):
        sums(list(range(n)), p, weighted)
        sums(list(reversed(range(n))), q, weighted)
    for i in range(n // 4, 3 * n // 4):
        scale = i + 2
        op = "-" if broken and i == n // 2 else "+"
        program.append(
            f"  if ({scale}UL*p{n - 1}+{scale + 1}UL*u{n - 1} != 0) "
            f"out += 19UL / ({scale}UL*(p{i}{op}q{i + 1})+{scale + 1}UL*(u{i}{op}v{i + 1}));"
        )
    program.extend(["  return out;", "}", ""])
    return {"cuts.c": "\n".join(program)}
