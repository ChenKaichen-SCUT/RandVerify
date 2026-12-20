from .money import charge as fee, transfer


def settle(pair, orders, enabled):
    for i in range(len(orders)):
        price, count = orders[i]
        pair = transfer(pair, fee(price, count), enabled)
    return pair
