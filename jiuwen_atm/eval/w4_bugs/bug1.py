def total(items):
    s = 0
    for x in items:
        s += x   # BUG: items may contain strings; should be int(x)
    return s

def test_total():
    assert total([1, 2, 3]) == 6
    assert total(["1", "2", "3"]) == 6   # this currently raises TypeError
