"""Tests for buntrl.advancement: the runner-advancement table (1.6c, D120-D121)."""
import numpy as np
import pandas as pd

from buntrl.advancement import advancement_table, moved_outcome
from buntrl.bip import INNING_OVER


def test_moved_outcome_follows_the_three_out_rule():
    assert moved_outcome("_2_", 1, 1, "out", 0) == ("_2_ 1", 1)            # a run-scoring groundout, 0 outs
    assert moved_outcome("_2_", 1, 1, "out", 2) == (INNING_OVER, 0)        # the same play at 2 outs: third out, no run
    assert moved_outcome("1__", 1, 1, "single", 2) == (INNING_OVER, 1)     # a hit with a runner thrown out keeps its run
    assert moved_outcome("___", 2, 0, "double_play", 1) == (INNING_OVER, 0)


def plays(rows):
    return pd.DataFrame(rows, columns=["base_out_bip", "bip_class", "end_base_out", "runs_on_bip"])


def test_rows_sum_to_one_and_a_thin_row_borrows_from_its_parent():
    # Runner on 3rd, 'out' class: many 0-out plays (half score the runner), one 1-out play.
    rows = [("__3 0", "out", "___ 1", 1)] * 50 + [("__3 0", "out", "__3 1", 0)] * 50 + [("__3 1", "out", "__3 2", 0)]
    t, fit = advancement_table(plays(rows))
    assert np.allclose(t.groupby(["start_state", "bip_class"])["prob"].sum(), 1)
    thin = t[t["start_state"] == "__3 1"].set_index(["end_state", "runs"])["prob"]
    # The 1-out row saw only 'runner holds', but its parent says half the time he scores: ___ 2 with a run.
    assert thin[("___ 2", 1)] > 0 and thin[("__3 2", 0)] > thin[("___ 2", 1)]
    # A 1-out play moved to 2 outs ends the inning with no run; the 0-out row never gets that outcome from itself.
    assert fit["rows"] == 2


def test_an_ended_play_counts_only_at_its_own_outs():
    rows = [("1__ 2", "out", INNING_OVER, 0)] * 10 + [("1__ 0", "out", "_2_ 1", 0)] * 10
    t, _ = advancement_table(plays(rows))
    zero_out = t[t["start_state"] == "1__ 0"]
    assert INNING_OVER not in set(zero_out["end_state"])
    two_out = t[t["start_state"] == "1__ 2"].set_index(["end_state", "runs"])["prob"]
    assert np.isclose(two_out[(INNING_OVER, 0)], 1.0)   # the moved 0-out plays also end the inning at 2 outs
