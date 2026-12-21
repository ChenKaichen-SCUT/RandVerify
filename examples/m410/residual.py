domain = {"x": (0, 1048575)}


def program(x):
    return x % 4


def spec(x):
    return program(x) != 3
