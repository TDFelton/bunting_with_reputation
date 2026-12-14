"""Logic tests for the base-out distributions by lineup slot (buntrl.data.base_out_by_slot, PLAN 1.4, D079).

A few hand-built PAs pin down the rules; they test the code, not Statcast's data.
"""
import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.data import BASE_OUT_STATES, base_out_by_slot

COLS = ["group", "season", "lineup_slot", "base_out", "inning", "alignment"]


def pas():
    rows = [("regular", 2026, k, "___ 0", 1, "Normal") for k in range(1, 10)]   # every slot leads off once
    rows += [
        ("regular", 2026, 1, "1__ 1", 3, "Normal"),
        ("regular", 2026, 1, "1__ 1", 5, None),         # no first-pitch alignment: counts (D079)
        ("regular", 2026, 2, "_2_ 0", 10, "Normal"),    # extra innings' automatic runner: counts (D079)
        ("regular", 2026, 2, "123 2", 9, "Strategic"),  # ninth inning: counts (D079)
        ("postseason", 2026, 1, "123 2", 4, "Normal"),  # left out: regular season only
        ("regular", 2025, 1, "123 2", 4, "Normal"),     # left out: another season
    ]
    return pd.DataFrame(rows, columns=COLS).astype({"lineup_slot": "Int64", "inning": "Int64"})


def test_shape_order_and_zero_fill():
    counts, shares = base_out_by_slot(pas(), 2026)
    assert counts.index.tolist() == list(range(1, config.LINEUP_SLOTS + 1))
    assert counts.columns.tolist() == BASE_OUT_STATES
    assert counts.loc[5, "123 2"] == 0 and shares.loc[5, "123 2"] == 0.0


def test_rows_sum_to_one():
    _, shares = base_out_by_slot(pas(), 2026)
    assert np.allclose(shares.sum(axis=1), 1.0, rtol=0, atol=config.ROW_SUM_TOL)


def test_scope_regular_season_of_one_season_with_every_inning_and_no_alignment_pas():
    counts, shares = base_out_by_slot(pas(), 2026)
    assert counts.loc[1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0] + [0, 2, 0, 0, 0, 0, 0, 0] + [0] * 8
    assert counts.loc[2, "_2_ 0"] == 1 and counts.loc[2, "123 2"] == 1
    assert counts.to_numpy().sum() == 13
    assert shares.loc[1, "1__ 1"] == pytest.approx(2 / 3)


def test_unknown_label_or_slot_raises():
    bad = pas()
    bad.loc[0, "base_out"] = "123 3"
    with pytest.raises(ValueError, match="unknown"):
        base_out_by_slot(bad, 2026)
    bad = pas()
    bad.loc[0, "lineup_slot"] = 10
    with pytest.raises(ValueError, match="unknown"):
        base_out_by_slot(bad, 2026)


def test_a_slot_with_no_pas_raises():
    with pytest.raises(ValueError, match="no PAs"):
        base_out_by_slot(pas().query("lineup_slot != 9"), 2026)
