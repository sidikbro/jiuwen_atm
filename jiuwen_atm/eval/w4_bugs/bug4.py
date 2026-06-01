def deduplicate(items):
    return list(set(items))   # BUG: doesn't preserve order

def test_deduplicate():
    assert deduplicate([3, 1, 2, 1, 3]) == [3, 1, 2]   # order-preserving expected
