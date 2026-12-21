domain = {"key": (0, 1073741823), "a": (0, 1), "b": (0, 1), "c": (0, 1), "d": (0, 1)}


def program(key, a, b, c, d):
    return (a + b, c + d) if key == 0 else (0, 0)


def spec(key, a, b, c, d):
    v = program(key, a, b, c, d)
    return (v[0] < 2 or a * b == 1) and (v[1] < 2 or c * d == 1)
