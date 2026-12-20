"""Fixed-length settlement batch with both equality and range obligations."""


def move(source, target, amount):
    if amount >= 0:
        if amount <= source:
            source -= amount
            target += amount
    return source, target


def verify(a: int, b: int, fee: int):
    initial = a + b
    before = a
    for i in range(8):
        a, b = move(a, b, fee + i)
        assert a + b == initial, "batch conserves balances"
    if before >= 0:
        assert a >= 0, "cannot overdraw a nonnegative initial balance"
