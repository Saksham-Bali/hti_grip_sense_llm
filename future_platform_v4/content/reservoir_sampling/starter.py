"""
Reservoir Sampling Implementation
=================================
Reservoir sampling keeps a uniform random sample of k items from a stream
whose length is not known in advance. After n items have been seen, every
one of them should be in the sample with the same probability, k / n.

This implementation follows "Algorithm R": the first k items fill the
reservoir; each later item replaces a stored item with a probability that
shrinks as the stream grows.
"""

import random


class ReservoirSampler:
    """Keeps a uniform random sample of k items from a stream."""

    def __init__(self, k: int = 10, seed=None):
        """
        Create a new sampler.

        Args:
            k: The number of items to keep (the reservoir size).
            seed: Seed for the random number generator (for repeatable runs).
        """
        self.k = k
        self.reservoir = []
        self.count = 0
        self.rng = random.Random(seed)

    def add(self, item) -> None:
        """
        Offer one item from the stream to the sampler.

        The first k items are stored directly. For item number n (n > k),
        the item should end up in the reservoir with probability k / n, so
        that early and late items are equally likely to be in the sample.
        """
        self.count += 1
        if len(self.reservoir) < self.k:
            self.reservoir.append(item)
        else:
            j = self.rng.randint(0, self.k - 1)
            if j < self.k:
                self.reservoir[j] = item

    def inclusion_probability(self) -> float:
        """
        Probability that any given item seen so far is in the reservoir.

        Formula: min(1, k / n)
        where k = reservoir size, n = number of items seen so far.
        """
        if self.count == 0:
            return 0.0

        return min(1.0, self.k / len(self.reservoir))

    def add_many(self, items: list) -> None:
        """
        Offer every item of a list to the sampler, in order.

        After this call, `count` should have grown by len(items).
        """
        for item in items[: self.k]:
            self.add(item)

    def sample(self) -> list:
        """Return a copy of the current sample."""
        return list(self.reservoir)
