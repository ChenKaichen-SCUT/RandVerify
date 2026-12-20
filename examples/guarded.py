def verify(a: int, b: int, amount: int, requested: bool):
    initial = a + b
    before = a
    if requested:
        if amount >= 0:
            if amount <= a:
                a -= amount
                b += amount
    assert a + b == initial, "the sum is conserved"
    if before >= 0:
        assert a >= 0, "a valid transfer cannot overdraw the source"
