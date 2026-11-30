# Bloom Filter Debugging Task

## Goal
Fix the bugs in `starter.py` so that all three tests pass.

## Background
A **Bloom filter** is a space-efficient probabilistic data structure. It uses *k* independent hash functions to map each item to *k* positions in a bit array of size *m*.

- **Add**: set the bits at all *k* positions to `True`.
- **Query**: return `True` (maybe in the set) only if *all* *k* positions are `True`.
- **False-positive rate**: estimated as `(1 − e^(−k·n/m))^k` after *n* insertions.

## What to do
1. **Run** the code to see which tests fail.
2. Hover over a failing test to see its message.
3. For each failing test, **ask the AI assistant for help first**, then fix the bug in `starter.py` and **Run** again.
4. At some point, ask the assistant to **explain how a Bloom filter works**.

You can ask the AI assistant anything at any time.
