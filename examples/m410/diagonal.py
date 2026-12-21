domain = {"i": (0, 1073741823), "j": (0, 1073741823), "a": (0, 1), "b": (0, 1)}


def program(i, j, a, b):
    return a + b if i == j else 0


def spec(i, j, a, b):
    count = program(i, j, a, b)
    return count <= 1 or a * b == 1
