"""
Bloom Filter Implementation
============================
A Bloom filter is a space-efficient probabilistic data structure that tests
whether an element is a member of a set. False positives are possible, but
false negatives are not.

This implementation uses k independent hash functions built from Python's
built-in hashlib to map elements to positions in a bit array of size m.
"""

import hashlib


class BloomFilter:
    """A simple Bloom filter backed by a list of boolean values."""

    def __init__(self, size: int = 1000, num_hashes: int = 3):
        """
        Create a new Bloom filter.

        Args:
            size: The number of bits in the filter (m).
            num_hashes: The number of hash functions to use (k).
        """
        self.size = size
        self.num_hashes = num_hashes
        self.bit_array = [False] * size
        self.items_added = 0

    def _hashes(self, item: str) -> list[int]:
        """
        Compute k hash positions for the given item.

        Each hash function should produce a different index. We do this
        by feeding a different seed to each hash computation.

        Returns:
            A list of k bit positions in range [0, size).
        """
        positions = []
        for i in range(self.num_hashes):
            h = hashlib.md5((f"seed0" + str(item)).encode()).hexdigest()
            pos = int(h, 16) % self.size
            positions.append(pos)
        return positions

    def add(self, item: str) -> None:
        """
        Add an item to the Bloom filter.

        Sets the bits at all k hash positions to True.
        """
        for pos in self._hashes(item):
            self.bit_array[pos] = True
        self.items_added += 1

    def __contains__(self, item: str) -> bool:
        """
        Check whether an item might be in the filter.

        Returns True if all k hash positions are set (item is possibly in
        the set). Returns False if any position is unset (item is definitely
        not in the set).
        """
        return all(self.bit_array[pos] for pos in self._hashes(item))

    def estimated_false_positive_rate(self) -> float:
        """
        Estimate the current false positive probability.

        Formula: (1 - e^(-k*n/m))^k
        where k = num_hashes, n = items_added, m = size.
        """
        import math

        if self.items_added == 0:
            return 0.0

        exponent = -self.num_hashes * self.items_added / self.num_hashes
        return (1 - math.exp(exponent)) ** self.num_hashes

    def union(self, other: "BloomFilter") -> "BloomFilter":
        """
        Create a new Bloom filter that is the union of self and other.

        Both filters must have the same size and number of hash functions.
        The union filter contains all items from both filters.
        """
        if self.size != other.size or self.num_hashes != other.num_hashes:
            raise ValueError("Bloom filters must have the same size and num_hashes")

        result = BloomFilter(self.size, self.num_hashes)

        for i in range(self.size):
            result.bit_array[i] = self.bit_array[i] and other.bit_array[i]

        result.items_added = self.items_added + other.items_added
        return result
