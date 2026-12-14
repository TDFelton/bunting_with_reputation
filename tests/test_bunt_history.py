"""Logic tests for the bunt histories and play order (buntrl.data.bunt_history and play_order, PLAN 1.3, D078).

A few hand-built PAs pin down the rules; they test the code, not Statcast's data.
"""
import pandas as pd

from buntrl.data import bunt_history, play_order

COLS = ["group", "season", "game_date", "play_date", "game_order", "game_pk", "at_bat_number", "batter", "bunt_attempt",
        "bunt_from_mlb_tag"]
ROWS = [
    # Batter 7, listed out of order: 2024 before 2023, and a later at-bat before an earlier one.
    ("regular", 2024, "2024-04-01", "2024-04-01", 1, 300, 5, 7, 0, 0),
    ("regular", 2023, "2023-09-30", "2023-09-30", 1, 200, 40, 7, 1, 1),
    ("regular", 2023, "2023-09-30", "2023-09-30", 1, 200, 12, 7, 0, 0),
    ("postseason", 2023, "2023-10-05", "2023-10-05", None, 250, 3, 7, 1, 0),   # a postseason bunt: left out (D075)
    ("regular", 2024, "2024-04-01", "2024-04-01", 1, 300, 30, 7, 1, 0),
    # Batter 8: a doubleheader whose game 1 has the larger game_pk; MLB's game number decides (D078).
    ("regular", 2024, "2024-05-01", "2024-05-01", 2, 299, 60, 8, 0, 0),
    ("regular", 2024, "2024-05-01", "2024-05-01", 1, 301, 2, 8, 1, 0),
    # Batter 9: game 400 suspended on 06-01 and finished 06-03 before that day's game 401. Statcast dates all of 400 on 06-01.
    ("regular", 2024, "2024-06-01", "2024-06-01", 1, 400, 10, 9, 0, 0),
    ("regular", 2024, "2024-06-01", "2024-06-03", 0, 400, 50, 9, 1, 0),
    ("regular", 2024, "2024-06-02", "2024-06-02", 1, 398, 7, 9, 0, 0),
    ("regular", 2024, "2024-06-03", "2024-06-03", 1, 401, 4, 9, 0, 0),
]


def history():
    pa = pd.DataFrame(ROWS, columns=COLS).astype({"game_order": "Int64"})
    return bunt_history(pa)


def test_postseason_pas_are_left_out():
    h = history()
    assert len(h) == 10 and 250 not in h["game_pk"].tolist()


def test_order_is_date_then_game_then_at_bat():
    h = history()
    seven = h[h["batter"] == 7]
    assert list(zip(seven["game_pk"], seven["at_bat_number"])) == [(200, 12), (200, 40), (300, 5), (300, 30)]


def test_doubleheader_follows_game_number_not_game_pk():
    eight = history().query("batter == 8")
    assert eight["game_pk"].tolist() == [301, 299]
    assert eight["bunts_before"].tolist() == [0, 1]


def test_resumed_part_goes_on_the_day_it_was_played_before_that_days_game():
    nine = history().query("batter == 9")
    assert list(zip(nine["game_pk"], nine["at_bat_number"])) == [(400, 10), (398, 7), (400, 50), (401, 4)]
    assert nine["bunts_before"].tolist() == [0, 0, 0, 1]


def test_counts_run_across_seasons_and_exclude_the_current_pa():
    h = history()
    seven = h[h["batter"] == 7]
    assert seven["seq"].tolist() == [0, 1, 2, 3]
    assert seven["bunts_before"].tolist() == [0, 0, 1, 1]   # the 2023 bunt carries into 2024


def test_tag_flag_is_carried():
    h = history()
    assert h.loc[(h["game_pk"] == 200) & (h["at_bat_number"] == 40), "bunt_from_mlb_tag"].item() == 1


def test_play_order_from_schedule_and_play_times():
    schedule = pd.DataFrame([
        # game_pk, status, game_number, start_time_utc, resume_game_date, resumed_from_date
        (400, "Final", 1, "2024-06-01T23:00:00Z", "2024-06-03", None),        # first listing of the suspended game
        (400, "Final", 1, "2024-06-03T17:00:00Z", None, "2024-06-01"),        # its resumption
        (401, "Final", 1, "2024-06-03T23:00:00Z", None, None),
        (299, "Final", 2, "2024-05-01T23:00:00Z", None, None),
        (301, "Final", 1, "2024-05-01T17:00:00Z", None, None),
        (500, "Postponed", 1, "2024-05-02T23:00:00Z", None, None),            # never played under this listing
    ], columns=["game_pk", "status", "game_number", "start_time_utc", "resume_game_date", "resumed_from_date"])
    plays = pd.DataFrame([(400, 10, "2024-06-01T23:40:00Z"), (400, 50, "2024-06-03T17:05:00Z")],
                         columns=["game_pk", "at_bat_number", "start_time_utc"])
    pa = pd.DataFrame([(400, 10, "2024-06-01"), (400, 50, "2024-06-01"), (401, 4, "2024-06-03"), (299, 60, "2024-05-01"),
                       (301, 2, "2024-05-01"), (900, 1, "2024-10-05")],   # 900: a postseason game, not in the schedule
                      columns=["game_pk", "at_bat_number", "game_date"], index=[10, 11, 12, 13, 14, 15])
    o = play_order(pa, schedule, plays)
    assert o.index.tolist() == pa.index.tolist()
    assert o["play_date"].tolist() == ["2024-06-01", "2024-06-03", "2024-06-03", "2024-05-01", "2024-05-01", "2024-10-05"]
    assert o["game_order"].tolist()[:5] == [1, 0, 1, 2, 1] and pd.isna(o["game_order"].iloc[5])
    assert o["resumed_part"].tolist() == [0, 1, 0, 0, 0, 0]
