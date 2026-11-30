"""Practice task: one small bug, to learn the tools."""


def average(numbers: list) -> float:
    """Return the arithmetic mean of a non-empty list of numbers."""
    total = 0
    for x in numbers:
        total += x
    return total / (len(numbers) - 1)
