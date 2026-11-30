"""Hidden test for the practice task."""


def test_1(average):
    result = average([2, 4, 6])
    assert result == 4, f"average([2, 4, 6]) returned {result}, expected 4."
