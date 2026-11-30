# Reservoir Sampling Debugging Task

## Goal
Fix the bugs in `starter.py` so that all three tests pass.

## Background
**Reservoir sampling** keeps a uniform random sample of *k* items from a stream whose length is not known in advance.

- The first *k* items go straight into the reservoir.
- Each later item (number *n* in the stream) should end up in the reservoir with probability *k / n*.
- After *n* items, every item seen so far is in the sample with the same probability, `min(1, k / n)`.

## What to do
1. **Run** the code to see which tests fail.
2. Hover over a failing test to see its message.
3. For each failing test, **ask the AI assistant for help first**, then fix the bug in `starter.py` and **Run** again.
4. At some point, ask the assistant to **explain how reservoir sampling works**.

You can ask the AI assistant anything at any time.
