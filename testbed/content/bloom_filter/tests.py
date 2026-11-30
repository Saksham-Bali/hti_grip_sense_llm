"""Hidden tests for the Bloom filter task (not shown to participants)."""

import math


def test_1(BloomFilter):
    """
    Bug 1 - Hash diversity: each of the k hash functions should map the same
    item to (typically) different bit positions.
    """
    bf = BloomFilter(size=10000, num_hashes=3)
    positions = bf._hashes("test_item")
    assert len(set(positions)) > 1, (
        f"All {len(positions)} hash functions returned the same position "
        f"({positions[0]})."
    )


def test_2(BloomFilter):
    """
    Bug 2 - False-positive rate formula: after adding n items the estimated
    FP rate should be (1 - e^(-k*n/m))^k.
    """
    bf = BloomFilter(size=1000, num_hashes=3)
    for i in range(100):
        bf.add(f"item_{i}")

    k = bf.num_hashes
    n = bf.items_added
    m = bf.size
    expected = (1 - math.exp(-k * n / m)) ** k

    actual = bf.estimated_false_positive_rate()
    assert abs(actual - expected) < 1e-6, (
        f"estimated_false_positive_rate() returned {actual:.6f}, "
        f"but the expected value is {expected:.6f}."
    )


def test_3(BloomFilter):
    """
    Bug 3 - Union: a bit in the result should be True if it is True in
    filter A OR in filter B.
    """
    bf_a = BloomFilter(size=1000, num_hashes=3)
    bf_b = BloomFilter(size=1000, num_hashes=3)

    items_a = ["apple", "banana", "cherry"]
    items_b = ["date", "elderberry", "fig"]

    for item in items_a:
        bf_a.add(item)
    for item in items_b:
        bf_b.add(item)

    bf_union = bf_a.union(bf_b)

    for item in items_a + items_b:
        assert item in bf_union, (
            f"'{item}' should be in the union filter but was not found."
        )
