domain = {"key": (0, 1073741823), "x": (0, 9999)}


def program(key, x):
    return 32 if key == 0 else x % 32
