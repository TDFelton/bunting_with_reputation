"""Logic tests for the PA table (buntrl.data.pa_table, PLAN 1.1a).

A few hand-built pitches pin down the rules; they test the code, not Statcast's data.
"""
import pandas as pd
import pytest

from buntrl.data import apply_mlb_bunt_tags, lineup_slots, pa_table

NA = pd.NA
COLS = ["at_bat_number", "pitch_number", "inning_topbot", "batter", "on_1b", "on_2b", "outs_when_up",
        "bat_score", "fld_score", "post_bat_score", "description", "des", "events", "if_fielding_alignment"]
ROWS = [
    # Top 1, away team batting. ab 1: single from bases empty; label changes after pitch 1.
    (1, 1, "Top", 101, NA, NA, 0, 0, 0, 0, "ball", NA, NA, "Standard"),
    (1, 2, "Top", 101, NA, NA, 0, 0, 0, 0, "hit_into_play", "A singles on a line drive.", "single", "Strategic"),
    # ab 2: foul bunt, then a sacrifice bunt with a runner on first.
    (2, 1, "Top", 102, 101, NA, 0, 0, 0, 0, "foul_bunt", NA, NA, "Strategic"),
    (2, 2, "Top", 102, 101, NA, 0, 0, 0, 0, "hit_into_play", "B out on a sacrifice bunt.", "sac_bunt", "Strategic"),
    # ab 3: double scores the runner from second.
    (3, 1, "Top", 103, NA, 101, 1, 0, 0, 1, "hit_into_play", "C doubles on a fly ball.", "double", "Infield shade"),
    # ab 4: truncated (inning ends on a baserunning out): not a PA, but it is the state after ab 3.
    (4, 1, "Top", 104, NA, 103, 1, 1, 0, 1, "ball", NA, "truncated_pa", "Standard"),
    # Bottom 1, home team batting, down 0-1: strikeout ends the half.
    (5, 1, "Bot", 201, NA, NA, 0, 0, 1, 0, "swinging_strike", "D strikes out swinging.", "strikeout", NA),
]


@pytest.fixture
def table():
    df = pd.DataFrame(ROWS, columns=COLS).assign(
        game_pk=1, game_type="R", game_date="2025-06-15", pitcher=900, stand="R", p_throws="L", inning=1,
        home_team="HOM", away_team="AWY", on_3b=NA, delta_run_exp=0.0)
    pa, dropped = pa_table(df, 2025)
    return pa.set_index("at_bat_number"), dropped


def test_only_real_pas_are_kept(table):
    pa, dropped = table
    assert pa.index.tolist() == [1, 2, 3, 5]
    assert dropped["reason"].tolist() == ["truncated_pa"]


def test_start_state_comes_from_the_first_pitch(table):
    pa, _ = table
    assert pa["base_out"].to_dict() == {1: "___ 0", 2: "1__ 0", 3: "_2_ 1", 5: "___ 0"}
    assert pa.loc[2, "bases"] == "1__" and pa.loc[3, "outs"] == 1


def test_next_state_uses_the_next_key_even_if_it_is_not_a_pa(table):
    pa, _ = table
    assert pa.loc[1, "next_base_out"] == "1__ 0"
    assert pa.loc[2, "next_base_out"] == "_2_ 1"
    assert pa.loc[3, "next_base_out"] == "_2_ 1"     # the truncated key's start state
    assert pd.isna(pa.loc[5, "next_base_out"])      # last key of its half-inning


def test_runs(table):
    pa, _ = table
    assert pa["runs_in_pa"].to_dict() == {1: 0, 2: 0, 3: 1, 5: 0}
    assert pa.loc[1, "runs_to_end_of_half"] == 1 and pa.loc[3, "runs_to_end_of_half"] == 1
    assert pa.loc[5, "runs_to_end_of_half"] == 0


def test_alignment_is_the_first_pitch_label_made_binary(table):
    pa, _ = table
    assert pa.loc[1, "if_alignment_first"] == "Standard" and pa.loc[1, "alignment"] == "Normal"
    assert pa.loc[2, "alignment"] == "Strategic"
    assert pa.loc[3, "alignment"] == "Normal"       # Infield shade counts as Normal (A5)
    assert pd.isna(pa.loc[5, "alignment"])


def test_bunt_flags(table):
    pa, _ = table
    assert pa.loc[2, "bunt_class"] == "bunt_in_play" and pa.loc[2, "bunt_attempt"] == 1
    assert pa.loc[2, "sac_bunt"] == 1
    assert pa.loc[[1, 3, 5], "bunt_attempt"].eq(0).all()
    assert not pa["unclassified_bunt_des"].any()


def test_teams_and_score_difference(table):
    pa, _ = table
    assert pa.loc[1, "batting_team"] == "AWY" and pa.loc[1, "fielding_team"] == "HOM"
    assert pa.loc[5, "batting_team"] == "HOM" and pa.loc[5, "score_diff"] == -1
    assert pa.loc[1, "n_pitches"] == 2 and pa.loc[1, "group"] == "regular"


def test_mlb_bunt_tags_add_hidden_bunts_and_keep_the_text_label():
    pa = pd.DataFrame({"game_pk": [1, 1, 1, 1, 1], "at_bat_number": [1, 2, 3, 4, 5],
                       "bunt_class": [None, "other_ending", "bunt_in_play", None, None],
                       "bunt_attempt": pd.array([0, 1, 1, 0, 0], dtype="int8")})
    tags = pd.DataFrame({"game_pk": [1, 1, 1, 1], "at_bat_number": [1, 2, 3, 4],
                         "trajectory": ["bunt_grounder", "bunt_popup", "bunt_grounder", "ground_ball"]})
    out = apply_mlb_bunt_tags(pa, tags).set_index("at_bat_number")
    assert out.loc[1, "bunt_class"] == "bunt_in_play" and out.loc[1, "bunt_attempt"] == 1     # hidden, no attempt before
    assert out.loc[1, "bunt_from_mlb_tag"] == 1 and pd.isna(out.loc[1, "bunt_class_text"])
    assert out.loc[2, "bunt_class"] == "bunt_in_play" and out.loc[2, "bunt_class_text"] == "other_ending"
    assert out.loc[3, "bunt_from_mlb_tag"] == 0                                                 # the text already had it
    assert pd.isna(out.loc[4, "bunt_class"]) and out.loc[4, "bunt_attempt"] == 0                # a swing stays a swing
    assert pd.isna(out.loc[5, "bunt_class"]) and out.loc[5, "bunt_from_mlb_tag"] == 0           # no tag pulled for this play


def test_lineup_slots_follow_the_batting_order_cycle():
    # One team-game: batters 1-9, then batter 1 again, then a pinch hitter (50) batting second.
    # The other team's PAs are interleaved and must not shift this team's cycle.
    batters = list(range(1, 10)) + [1, 50]
    awy_pas = pd.DataFrame({"game_pk": 7, "batting_team": "AWY", "at_bat_number": range(1, 23, 2), "batter": batters})
    hom_pas = pd.DataFrame({"game_pk": 7, "batting_team": "HOM", "at_bat_number": range(2, 9, 2),
                            "batter": [61, 62, 63, 64]})
    pa = pd.concat([awy_pas, hom_pas], ignore_index=True)
    out = lineup_slots(pa)
    awy = out[pa["batting_team"] == "AWY"]
    assert awy["lineup_slot"].tolist() == list(range(1, 10)) + [1, 2]   # the pinch hitter takes slot 2
    assert awy["is_starter"].tolist() == [True] * 10 + [False]
    assert out.loc[pa["batting_team"] == "HOM", "lineup_slot"].tolist() == [1, 2, 3, 4]
