"""Logic tests for the run-expectancy tables and PA run values (buntrl.rewards, PLAN 1.1b).

Hand-built PAs and pitches pin down the rules; they test the code, not Statcast's data.
"""
import pandas as pd
import pytest

from buntrl import config
from buntrl.data import BASE_OUT_STATES, base_out_state
from buntrl.rewards import (END_OF_HALF, N_RE288_CELLS, half_inning_transitions, markov_re, pa_run_values,
                            pitch_cell, pitch_states, pitch_transitions, re24_table, re288_table)

NA = pd.NA


def test_base_out_labels_are_the_24_states_base_out_state_writes():
    assert len(BASE_OUT_STATES) == config.N_BASE_OUT == len(set(BASE_OUT_STATES))
    df = pd.DataFrame({"on_1b": [1, NA], "on_2b": [NA, NA], "on_3b": [1, NA], "outs_when_up": [2, 0]})
    assert set(base_out_state(df)) <= set(BASE_OUT_STATES)
    assert "1_3 2" in BASE_OUT_STATES and "___ 0" in BASE_OUT_STATES and "123 1" in BASE_OUT_STATES


def test_re24_uses_only_build_seasons_regular_season_and_innings_1_to_8():
    rows = [(2023, "regular", 1, "___ 0", 1), (2025, "regular", 8, "___ 0", 0),
            (2026, "regular", 1, "___ 0", 9),      # not a build season
            (2023, "postseason", 1, "___ 0", 9),   # postseason
            (2024, "regular", 9, "___ 0", 9),      # inning 9
            (2024, "regular", 3, "1__ 2", 2)]
    pa = pd.DataFrame(rows, columns=["season", "group", "inning", "base_out", "runs_to_end_of_half"])
    t = re24_table(pa)
    assert t.loc["___ 0", "n"] == 2 and t.loc["___ 0", "re24"] == pytest.approx(0.5)
    assert t.loc["1__ 2", "re24"] == pytest.approx(2.0)
    assert t.index.tolist() == BASE_OUT_STATES and pd.isna(t.loc["123 2", "re24"])   # all 24 rows kept


RE = pd.Series({"___ 0": 0.5, "1__ 0": 0.9, "___ 1": 0.25, "___ 2": 0.1})


def test_pa_run_value_is_the_change_in_re_plus_runs():
    pa = pd.DataFrame({"base_out": ["___ 0", "___ 0", "___ 1"],
                       "next_base_out": ["1__ 0", "___ 0", NA],
                       "runs_in_pa": [0, 1, 0]})
    v = pa_run_values(pa, RE)["pa_run_value"]
    assert v[0] == pytest.approx(0.9 - 0.5)      # a single
    assert v[1] == pytest.approx(0.5 - 0.5 + 1)  # a home run: exactly one run
    assert v[2] == pytest.approx(0 - 0.25)       # ends the half-inning: next RE = 0


def test_run_values_telescope_over_a_half_inning():
    # A half-inning's values add up to its runs minus the RE it started with.
    pa = pd.DataFrame({"base_out": ["___ 0", "1__ 0", "___ 1", "___ 2"],
                       "next_base_out": ["1__ 0", "___ 1", "___ 2", NA],
                       "runs_in_pa": [0, 1, 0, 0]})
    assert pa_run_values(pa, RE)["pa_run_value"].sum() == pytest.approx(1 - 0.5)


def test_an_unknown_state_is_an_error_not_a_zero():
    pa = pd.DataFrame({"base_out": ["123 2"], "next_base_out": [NA], "runs_in_pa": [0]})
    with pytest.raises(ValueError, match="123 2"):
        pa_run_values(pa, RE)


def pitch_rows(rows):
    cols = ["at_bat_number", "pitch_number", "inning", "on_1b", "outs_when_up", "balls", "strikes",
            "bat_score", "post_bat_score", "is_pa"]
    df = pd.DataFrame(rows, columns=cols)
    return pitch_states(df.assign(game_pk=1, inning_topbot="Top", on_2b=NA, on_3b=NA))


def test_pitch_states_count_runs_from_each_pitch_to_the_half_inning_end():
    p = pitch_rows([(1, 1, 1, NA, 0, 0, 0, 0, 0, True),
                    (1, 2, 1, NA, 0, 1, 0, 0, 1, True),    # a run scores on this pitch
                    (2, 1, 1, NA, 0, 0, 0, 1, 2, False)])  # and one in a key that isn't a PA
    assert p["runs_to_end_of_half"].tolist() == [2, 2, 1]
    assert p["base_out"].tolist() == ["___ 0"] * 3


def test_transitions_follow_keys_and_account_for_every_run():
    p = pitch_rows([(1, 1, 1, NA, 0, 0, 0, 0, 0, True),
                    (1, 2, 1, NA, 0, 1, 0, 0, 1, True),    # a solo home run: state stays ___ 0
                    (2, 1, 1, NA, 0, 0, 0, 1, 1, True),
                    (3, 1, 1, NA, 1, 0, 0, 1, 1, False),   # a key that isn't a PA still counts
                    (4, 1, 2, NA, 0, 0, 0, 1, 1, True)])   # next inning, a new half
    t = half_inning_transitions(p)
    i = {s: n for n, s in enumerate(BASE_OUT_STATES)}
    assert t["from_state"].tolist() == [i["___ 0"], i["___ 0"], i["___ 1"], i["___ 0"]]
    assert t["to_state"].tolist() == [i["___ 0"], i["___ 1"], END_OF_HALF, END_OF_HALF]
    assert t["runs"].tolist() == [1, 0, 0, 0]
    assert t["half"].tolist() == [0, 0, 0, 1]


def test_markov_re_solves_a_chain_with_a_known_answer():
    # From ___ 2: half the visits score a run and stay put; half end the inning. RE = 0.5 + 0.5 RE = 1.
    i = BASE_OUT_STATES.index("___ 2")
    n = len(BASE_OUT_STATES)
    other = [s for s in range(n) if s != i]   # every other state just ends the half-inning, scoreless
    from_state = pd.array([i, i] + other).to_numpy(dtype=int)
    to_state = pd.array([i, END_OF_HALF] + [END_OF_HALF] * len(other)).to_numpy(dtype=int)
    runs = pd.array([1.0, 0.0] + [0.0] * len(other)).to_numpy(dtype=float)
    re = markov_re(from_state, to_state, runs)
    assert re[i] == pytest.approx(1.0)
    assert re[other[0]] == pytest.approx(0.0)


def test_pitch_cells_follow_state_then_count():
    df = pd.DataFrame({"base_out": ["___ 0", "___ 0", "1__ 0", "123 2"], "balls": [0, 1, 0, 3], "strikes": [0, 2, 0, 2]})
    assert pitch_cell(df).tolist() == [0, 5, 12, N_RE288_CELLS - 1]


def test_pitch_transitions_follow_pitches_count_runs_and_skip_impossible_counts():
    p = pitch_rows([(1, 1, 1, NA, 0, 0, 0, 0, 0, True),
                    (1, 2, 1, NA, 0, 1, 0, 0, 1, True),    # a solo home run on this pitch
                    (2, 1, 1, NA, 0, 4, 0, 1, 1, True),    # impossible count: stepped over
                    (2, 2, 1, NA, 0, 0, 1, 1, 1, True),
                    (3, 1, 2, NA, 0, 0, 0, 0, 0, False)])  # next inning: a new half
    t = pitch_transitions(p)
    assert t["from_cell"].tolist() == [0, 3, 1, 0]        # 0-0, 1-0, 0-1 of ___ 0, then 0-0 again
    assert t["to_cell"].tolist() == [3, 1, N_RE288_CELLS, N_RE288_CELLS]
    assert t["runs"].tolist() == [0, 1, 0, 0]
    assert t["half"].tolist() == [0, 0, 0, 1]
    assert t["is_pa"].tolist() == [True, True, True, False]


def test_markov_re_works_on_the_288_cell_chain():
    # One PA: from 0-0, half the pitches end the half with a run; half go to 1-0, which ends it scoreless.
    from_cell = pd.array([0, 0, 3]).to_numpy(dtype=int)
    to_cell = pd.array([N_RE288_CELLS, 3, N_RE288_CELLS]).to_numpy(dtype=int)
    runs = pd.array([1.0, 0.0, 0.0]).to_numpy(dtype=float)
    # Every other cell needs a visit to keep the system solvable; each ends the half-inning scoreless.
    others = [c for c in range(N_RE288_CELLS) if c not in (0, 3)]
    fc = pd.array(list(from_cell) + others).to_numpy(dtype=int)
    tc = pd.array(list(to_cell) + [N_RE288_CELLS] * len(others)).to_numpy(dtype=int)
    rs = pd.array(list(runs) + [0.0] * len(others)).to_numpy(dtype=float)
    re = markov_re(fc, tc, rs, n_states=N_RE288_CELLS)
    assert re[0] == pytest.approx(0.5) and re[3] == pytest.approx(0.0)


def test_re288_groups_by_state_and_count_and_filters():
    p = pitch_rows([(1, 1, 1, NA, 0, 0, 0, 0, 1, True),
                    (2, 1, 1, NA, 0, 0, 0, 1, 1, True),
                    (2, 2, 1, NA, 0, 1, 2, 1, 1, True),
                    (3, 1, 1, NA, 0, 0, 0, 1, 1, False),   # not a real PA
                    (4, 1, 1, NA, 0, 4, 0, 1, 1, True),    # impossible count
                    (5, 1, 9, NA, 0, 0, 0, 0, 3, True)])   # inning 9
    t = re288_table(p)
    assert len(t) == config.N_BASE_OUT * (config.MAX_BALLS + 1) * (config.MAX_STRIKES + 1) == 288
    assert t.loc[("___ 0", 0, 0), "n"] == 2 and t.loc[("___ 0", 0, 0), "re288"] == pytest.approx(0.5)
    assert t.loc[("___ 0", 1, 2), "n"] == 1 and t.loc[("___ 0", 1, 2), "re288"] == pytest.approx(0.0)
    assert t.loc[("123 2", 3, 2), "n"] == 0 and pd.isna(t.loc[("123 2", 3, 2), "re288"])
