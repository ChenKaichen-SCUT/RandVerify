import shop.orders as batch
from shop.money import charge


def settlement(pair: tuple[int, int], orders: tuple[tuple[int, int], tuple[int, int]], run: bool):
    a, b = batch.settle(pair, orders, run)
    assert a + b == pair[0] + pair[1], "conservation"
    if pair[0] >= 0:
        assert a >= 0, "no overdraft"


def pricing(q: int, price: int):
    assert charge(price, q) == price*q, "unit price contract"


def installments(n: int, price: int):
    bound = n if n >= 0 else 0
    i = 0
    total = 0
    while i < bound:
        invariant(i >= 0)
        invariant(i <= bound)
        invariant(total == i * price)
        decreases(bound - i)
        total += charge(price, 1)
        i += 1
    if n >= 0:
        assert i == n, "all payments posted"
        assert total == price * i, "value of the ledger"
