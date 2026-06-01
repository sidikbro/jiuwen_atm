def safe_divide(a, b):
    return a / b   # BUG: should handle b == 0

def test_safe_divide():
    assert safe_divide(10, 2) == 5.0
    assert safe_divide(10, 0) == 0.0   # currently fails: ZeroDivisionError
