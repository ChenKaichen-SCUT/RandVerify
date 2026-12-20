def verify(a: int, b: int, amount: int, fast: bool, retry: bool, cancelled: bool):
    initial = a + b
    if fast:
        a -= amount
        b += amount
        if retry:
            if not cancelled:
                b += amount
    assert a + b == initial, "a retried transfer must count exactly once"
