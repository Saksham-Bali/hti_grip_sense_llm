"""Hidden tests for the reservoir sampling task (not shown to participants)."""


def test_1(ReservoirSampler):
    """
    Bug 1 - Uniformity: items from the first half of the stream should make up
    about half of the sample. Fixed seeds make the result repeatable.
    """
    k, n, trials = 10, 200, 200
    early = 0
    for t in range(trials):
        s = ReservoirSampler(k, seed=t)
        for i in range(n):
            s.add(i)
        early += sum(1 for x in s.reservoir if x < n // 2)
    share = early / (k * trials)
    assert 0.40 <= share <= 0.60, (
        f"Items from the first half of the stream make up {share:.0%} of the sample; "
        f"expected about 50%. Early and late items are not equally likely to be kept."
    )


def test_2(ReservoirSampler):
    """
    Bug 2 - Inclusion probability: after n items the probability that a given
    item is in the reservoir should be min(1, k / n).
    """
    s = ReservoirSampler(10, seed=1)
    for i in range(200):
        s.add(i)
    expected = min(1.0, s.k / s.count)
    actual = s.inclusion_probability()
    assert abs(actual - expected) < 1e-9, (
        f"inclusion_probability() returned {actual:.4f}, "
        f"but the expected value is {expected:.4f}."
    )


def test_3(ReservoirSampler):
    """
    Bug 3 - add_many: every item of the list must be offered to the sampler.
    """
    s = ReservoirSampler(10, seed=3)
    s.add_many(list(range(100)))
    assert s.count == 100, (
        f"add_many() offered {s.count} of 100 items to the sampler; "
        f"every item in the list must be offered."
    )
    assert len(s.reservoir) == 10, (
        f"The reservoir holds {len(s.reservoir)} items after add_many(); expected 10."
    )
