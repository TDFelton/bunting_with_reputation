"""Logic tests for the pitch table (buntrl.data.pitch_table, PLAN 1.1c).

Hand-built pitches pin down the rules; they test the code, not Statcast's data.
"""
import pandas as pd
import pytest

from buntrl import config
from buntrl.data import next_count, pitch_table

COLS = ["at_bat_number", "pitch_number", "balls", "strikes", "description"]
ROWS = [
    # PA 1: take, foul with 2 strikes changes nothing, then a home run swung at.
    (1, 1, 0, 2, "ball"), (1, 2, 1, 2, "foul"), (1, 3, 1, 2, "hit_into_play"),
    # PA 2: swing, foul bunt (first attempt), take, fair bunt.
    (2, 1, 0, 0, "swinging_strike"), (2, 2, 0, 1, "foul_bunt"), (2, 3, 0, 2, "ball"), (2, 4, 1, 2, "hit_into_play"),
    # PA 3: a foul tip with 2 strikes is strike three, unlike a foul.
    (3, 1, 0, 2, "foul_tip"),
    # PA 4: ball four on a blocked ball.
    (4, 1, 3, 0, "blocked_ball"),
    # A key that isn't a real PA: not in the PA table, so not in the pitch table.
    (9, 1, 0, 0, "ball"),
]
PA = pd.DataFrame({
    "game_pk": 1, "at_bat_number": [1, 2, 3, 4], "bunt_class": [None, "bunt_in_play", None, None],
    "bunt_attempt": [0, 1, 0, 0], "alignment": ["Normal", "Strategic", None, "Normal"], "base_out": ["___ 0"] * 4,
    "events": ["home_run", "sac_bunt", "strikeout", "walk"], "season": 2025, "group": "regular", "lineup_slot": [1, 2, 3, 4]})


@pytest.fixture
def table():
    df = pd.DataFrame(ROWS, columns=COLS).assign(game_pk=1)
    return pitch_table(df, PA)


def result(t, ab, n, col):
    return t.loc[(t["at_bat_number"] == ab) & (t["pitch_number"] == n), col].iat[0]


def test_every_description_in_the_data_is_mapped():
    assert {"ball", "foul_tip", "bunt_foul_tip", "swinging_pitchout", "automatic_ball", "automatic_strike"} <= set(config.PITCH_RESULT_MAP)


def test_an_unmapped_description_is_an_error():
    df = pd.DataFrame([(1, 1, 0, 0, "new_kind_of_pitch")], columns=COLS).assign(game_pk=1)
    with pytest.raises(ValueError, match="new_kind_of_pitch"):
        pitch_table(df, PA)


def test_only_real_pas_are_kept(table):
    t, _ = table
    assert sorted(t["at_bat_number"].unique()) == [1, 2, 3, 4]


def test_a_fair_bunt_is_told_apart_from_a_swung_ball_in_play(table):
    t, _ = table
    assert result(t, 1, 3, "result") == "in_play" and result(t, 1, 3, "action") == "swing"
    assert result(t, 2, 4, "result") == "fair_bunt" and result(t, 2, 4, "action") == "bunt"


def test_actions(table):
    t, _ = table
    assert result(t, 1, 1, "action") == "take" and result(t, 2, 1, "action") == "swing"
    assert result(t, 2, 2, "action") == "bunt" and result(t, 3, 1, "result") == "whiff"


def test_bunt_phase_marks_before_first_attempt_and_after(table):
    t, _ = table
    assert [result(t, 2, n, "bunt_phase") for n in (1, 2, 3, 4)] == ["before", "first_attempt", "after", "after"]
    assert (t.loc[t["at_bat_number"] == 1, "bunt_phase"] == "no_attempt").all()


def test_the_final_pitch_is_marked(table):
    t, _ = table
    assert result(t, 2, 4, "is_final_pitch") and not result(t, 2, 3, "is_final_pitch")


def test_the_check_confirms_counts_and_endings(table):
    _, check = table
    assert check["pitch_pairs"] == check["next_count_matches"] == 5
    assert check["pas"] == check["final_pitch_explains_the_end"] == 4


def test_next_count():
    assert next_count(0, 0, "ball") == (1, 0)
    assert next_count(3, 1, "ball") is None
    assert next_count(1, 2, "foul") == (1, 2)
    assert next_count(1, 1, "foul") == (1, 2)
    assert next_count(1, 2, "foul_bunt") is None        # a two-strike foul bunt is a strikeout
    assert next_count(1, 2, "whiff") is None
    assert next_count(0, 0, "in_play") is None
