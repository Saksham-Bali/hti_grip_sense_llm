"""Change #3: predefined, independently counterbalanced schedule."""
from collections import Counter

from v4 import plan as planmod

CONDS = ("control", "repair", "no_repair")


def test_each_row_has_every_condition_per_type_and_alternates():
    rows = planmod.load_schedule()
    assert len(rows) == 6
    for row in rows:
        assert len(row) == 6
        types = [e["type"] for e in row]
        assert all(a != b for a, b in zip(types, types[1:])), "types alternate"
        for t in ("code", "mcq"):
            assert sorted(e["condition"] for e in row if e["type"] == t) == sorted(CONDS)
            assert len({e["item"] for e in row if e["type"] == t}) == 3


def test_block_balance_position_and_item():
    rows = planmod.load_schedule()
    pc = Counter((p, e["condition"]) for row in rows for p, e in enumerate(row))
    assert set(pc.values()) == {2} and len(pc) == 18, "each position x condition twice per block"
    ic = Counter((e["item"], e["condition"]) for row in rows for e in row)
    assert set(ic.values()) == {2} and len(ic) == 18, "each item x condition twice per block"
    ctrl_positions = Counter(p for row in rows for p, e in enumerate(row) if e["condition"] == "control")
    assert set(ctrl_positions) == set(range(6)), "control is not at fixed positions"


def test_prefixes_stay_reasonably_balanced():
    rows = planmod.load_schedule()
    for n in (2, 3, 4):
        ic = Counter((e["item"], e["condition"]) for row in rows[:n] for e in row)
        assert max(ic.values()) - min(ic.get((i, c), 0) for i in {e["item"] for r in rows for e in r} for c in CONDS) <= 2


def test_participants_map_to_rows_and_dev_override():
    rows = {planmod.schedule_row(f"P{k:02d}") for k in range(5, 11)}
    assert rows == set(range(6)), "six consecutive participants cover the whole block"
    assert planmod.schedule_row("DEV", 4) == 4
    assert planmod.schedule_row("P07", 4) == planmod.schedule_row("P07"), "real IDs ignore overrides"
    p = planmod.make_plan("P07")
    mcq = [e for e in p["exercises"] if e["type"] == "mcq"]
    assert all(e["option_order"] and len(e["option_order"]) == 4 for e in mcq)
    assert planmod.valid_participant_id("P12") and planmod.valid_participant_id("DEV-test")
    assert not planmod.valid_participant_id("hello")
