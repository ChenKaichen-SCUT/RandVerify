"""Use with --library pointing to the Python 3.13 calendar.py source."""


def verify(year: int, month: int):
    if month >= 1:
        if month <= 12:
            y, m = _nextmonth(year, month)
            assert m >= 1
            assert m <= 12
            py, pm = _prevmonth(y, m)
            assert py == year, "next then previous restores the year"
            assert pm == month, "next then previous restores the month"
