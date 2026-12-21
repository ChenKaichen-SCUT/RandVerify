domain = {"x": (0, 5), "y": (0, 5), "z": (0, 5)}


def program(x, y, z):
    a = min(x, y)
    b = max(x, y)
    c = min(b, z)
    return min(a, c), max(a, c), max(a, c)
