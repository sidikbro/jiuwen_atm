def average(items):
    return sum(items) / len(items)   # BUG: ZeroDivisionError on empty list

def test_average():
    assert average([1, 2, 3]) == 2.0
    assert average([]) == 0.0   # currently fails: ZeroDivisionError
