"""Use --library examples/transfer.py and select one contract with --entry."""
from .transfer import transfer  # For native replay. RandVerify reads --library.


def conservation(a: int, b: int, amount: int, enabled: bool):
    source, target = transfer(a, b, amount, enabled)
    assert source + target == a + b, "total is conserved"


def no_overdraft(a: int, b: int, amount: int, enabled: bool):
    if a >= 0:
        if amount >= 0:
            source, target = transfer(a, b, amount, enabled)
            assert source >= 0, "source stays nonnegative"


def within_balance(a: int, b: int, amount: int, enabled: bool):
    if a >= 0:
        if amount >= 0:
            if amount <= a:
                source, target = transfer(a, b, amount, enabled)
                assert source >= 0, "source stays nonnegative with sufficient funds"
