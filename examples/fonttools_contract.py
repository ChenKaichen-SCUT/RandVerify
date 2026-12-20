"""Pass the installed fontTools/misc/arrayTools.py as --library. Exact integers only."""


def verify(x0: int, y0: int, x1: int, y1: int, dx: int, dy: int, sx: int, sy: int):
    rect = (x0, y0, x1, y1)
    before = rectArea(rect)
    shifted = offsetRect(rect, dx, dy)
    assert rectArea(shifted) == before, "translation preserves signed area"
    scaled = scaleRect(shifted, sx, sy)
    assert rectArea(scaled) == before * sx * sy, "scaling multiplies signed area"
    u, v, w, z = insetRect(insetRect(rect, dx, dy), -dx, -dy)
    assert u == x0
    assert v == y0
    assert w == x1
    assert z == y1
