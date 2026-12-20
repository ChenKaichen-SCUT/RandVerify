def charge(price, count):
    return price * count


def transfer(pair, amount, enabled):
    a, b = pair
    if enabled:
        if amount >= 0:
            if amount <= a:
                a -= amount
                b += amount
    return a, b
