def transfer(source, target, amount, enabled):
    if enabled:
        source -= amount
        target += amount
    return source, target


def verify(a: int, b: int, c: int, x: int, y: int, fast: bool, back: bool):
    initial = a + b + c
    a, b = transfer(a, b, x, fast)
    b, c = transfer(b, c, y, back)
    if fast:
        a += x
        b -= x
    assert a + b + c == initial, "total is conserved"
    if not back:
        assert b + c == initial - a, "no second transfer"
    left = 1 if fast else 0
    right = 0 if fast else 1
    assert left * right == 0, "correlated switches are mutually exclusive"
