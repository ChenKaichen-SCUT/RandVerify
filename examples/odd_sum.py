"""The two marker calls are logical annotations for the verifier."""


def verify(n: int, scale: int):
    bound = n if n >= 0 else 0
    i = 0
    total = 0
    while i < bound:
        invariant(i >= 0)
        invariant(i <= bound)
        invariant(total == i * i * scale)
        decreases(bound - i)
        total += (2*i + 1) * scale
        i += 1
    assert i == bound, "all iterations completed"
    assert total == i * i * scale, "weighted odd numbers give the scaled square"
