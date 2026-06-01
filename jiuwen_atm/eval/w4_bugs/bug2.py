def filter_positive(items):
    return [x for x in items if x > 0]   # BUG: should be >= 0 to match docstring "non-negative"

def test_filter_positive():
    assert filter_positive([0, 1, -1, 2]) == [0, 1, 2]   # currently fails: [1, 2]
