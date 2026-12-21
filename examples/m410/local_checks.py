domain = {
    "a": (0, 1),
    "b": (0, 1),
    "c": (0, 1),
    "d": (0, 1),
    "e": (0, 1),
    "f": (0, 1),
    "g": (0, 1),
    "h": (0, 1),
    "i": (0, 1),
    "j": (0, 1),
}


def program(a, b, c, d, e, f, g, h, i, j):
    return a, b, c, d, e, f, g, h, i, j


def spec(a, b, c, d, e, f, g, h, i, j):
    v = program(a, b, c, d, e, f, g, h, i, j)
    return (
        (v[0] + v[1] < 2 or v[0] * v[1] == 1)
        and (v[0] + v[2] < 2 or v[0] * v[2] == 1)
        and (v[1] + v[2] < 2 or v[1] * v[2] == 1)
        and (v[0] + v[3] < 2 or v[0] * v[3] == 1)
        and (v[1] + v[3] < 2 or v[1] * v[3] == 1)
        and (v[2] + v[3] < 2 or v[2] * v[3] == 1)
        and (v[0] + v[4] < 2 or v[0] * v[4] == 1)
        and (v[1] + v[4] < 2 or v[1] * v[4] == 1)
        and (v[2] + v[4] < 2 or v[2] * v[4] == 1)
        and (v[3] + v[4] < 2 or v[3] * v[4] == 1)
        and (v[0] + v[5] < 2 or v[0] * v[5] == 1)
        and (v[1] + v[5] < 2 or v[1] * v[5] == 1)
        and (v[2] + v[5] < 2 or v[2] * v[5] == 1)
        and (v[3] + v[5] < 2 or v[3] * v[5] == 1)
        and (v[4] + v[5] < 2 or v[4] * v[5] == 1)
        and (v[0] + v[6] < 2 or v[0] * v[6] == 1)
        and (v[1] + v[6] < 2 or v[1] * v[6] == 1)
        and (v[2] + v[6] < 2 or v[2] * v[6] == 1)
        and (v[3] + v[6] < 2 or v[3] * v[6] == 1)
        and (v[4] + v[6] < 2 or v[4] * v[6] == 1)
        and (v[5] + v[6] < 2 or v[5] * v[6] == 1)
        and (v[0] + v[7] < 2 or v[0] * v[7] == 1)
        and (v[1] + v[7] < 2 or v[1] * v[7] == 1)
        and (v[2] + v[7] < 2 or v[2] * v[7] == 1)
        and (v[3] + v[7] < 2 or v[3] * v[7] == 1)
        and (v[4] + v[7] < 2 or v[4] * v[7] == 1)
        and (v[5] + v[7] < 2 or v[5] * v[7] == 1)
        and (v[6] + v[7] < 2 or v[6] * v[7] == 1)
        and (v[0] + v[8] < 2 or v[0] * v[8] == 1)
        and (v[1] + v[8] < 2 or v[1] * v[8] == 1)
        and (v[2] + v[8] < 2 or v[2] * v[8] == 1)
        and (v[3] + v[8] < 2 or v[3] * v[8] == 1)
        and (v[4] + v[8] < 2 or v[4] * v[8] == 1)
        and (v[5] + v[8] < 2 or v[5] * v[8] == 1)
        and (v[6] + v[8] < 2 or v[6] * v[8] == 1)
        and (v[7] + v[8] < 2 or v[7] * v[8] == 1)
        and (v[0] + v[9] < 2 or v[0] * v[9] == 1)
        and (v[1] + v[9] < 2 or v[1] * v[9] == 1)
        and (v[2] + v[9] < 2 or v[2] * v[9] == 1)
        and (v[3] + v[9] < 2 or v[3] * v[9] == 1)
        and (v[4] + v[9] < 2 or v[4] * v[9] == 1)
        and (v[5] + v[9] < 2 or v[5] * v[9] == 1)
        and (v[6] + v[9] < 2 or v[6] * v[9] == 1)
        and (v[7] + v[9] < 2 or v[7] * v[9] == 1)
        and (v[8] + v[9] < 2 or v[8] * v[9] == 1)
    )
