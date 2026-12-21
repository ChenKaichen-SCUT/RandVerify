domain = {"x": (0, 127), "y": (0, 127)}


def program(x, y):
    transfer = min(x, y)
    return x - transfer, y + transfer
