"""Tests for as-of batter features: a PA may use only what was known before its date."""
import numpy as np
import pandas as pd
import pytest

from buntrl.features import (as_of_totals, fit_normal_prior, normal_posterior, pa_xwoba_value, regular_season_as_of,
                             season_chain, speed_as_of)


@pytest.fixture
def pas():
    return pd.DataFrame({
        "batter": [1, 1, 1, 1, 2],
        "game_date": ["2026-04-01", "2026-04-02", "2026-04-02", "2026-04-03", "2026-04-02"],
        "x": [0.5, 1.0, 2.0, 4.0, 9.0],
        "d": [1.0, 1.0, 1.0, 1.0, 1.0]})


def test_first_date_has_nothing_before_it(pas):
    out = as_of_totals(pas, "x", "d")
    assert out.loc[0, "x"] == 0 and out.loc[0, "d"] == 0
    assert out.loc[4, "x"] == 0   # batter 2's first date, even though batter 1 played earlier


def test_same_date_is_left_out_so_a_doubleheader_cant_leak(pas):
    out = as_of_totals(pas, "x", "d")
    assert out.loc[1, "x"] == pytest.approx(0.5) and out.loc[2, "x"] == pytest.approx(0.5)
    assert out.loc[1, "d"] == 1 and out.loc[2, "d"] == 1


def test_later_dates_see_everything_before_them_and_nothing_after(pas):
    out = as_of_totals(pas, "x", "d")
    assert out.loc[3, "x"] == pytest.approx(3.5)   # 0.5 + 1 + 2, not the 4 on its own date
    assert out.loc[3, "d"] == 3


def test_the_result_lines_up_with_the_input_order(pas):
    shuffled = pas.sample(frac=1, random_state=0)
    out = as_of_totals(shuffled, "x", "d")
    assert out.index.tolist() == shuffled.index.tolist()
    assert out.loc[3, "x"] == pytest.approx(3.5)


def test_a_pa_value_is_expected_on_contact_and_actual_otherwise():
    out = pa_xwoba_value(pd.DataFrame({
        "woba_denom": [1, 1, 0, None],
        "woba_value": [0.9, 0.7, 0.0, 0.9],
        "estimated_woba_using_speedangle": [0.4, None, None, None]}))
    assert out["xw_value"].tolist() == pytest.approx([0.4, 0.7, 0.0, 0.0])
    assert out["xw_denom"].tolist() == [1, 1, 0, 0]   # a sacrifice bunt or an untracked play adds nothing


def test_the_posterior_matches_bayes_rule_by_hand():
    # Prior Normal(0.3, 0.001); 100 trials averaging 0.4 with sigma2 = 0.2 means data variance 0.002.
    mean, var = normal_posterior(0.3, 0.001, 40.0, 100, 0.2)
    assert var == pytest.approx(1 / (1 / 0.001 + 1 / 0.002))
    assert mean == pytest.approx((0.3 / 0.001 + 0.4 / 0.002) * var)


def test_the_posterior_with_no_trials_is_the_prior():
    mean, var = normal_posterior(0.3, 0.001, 0.0, 0, 0.2)
    assert mean == pytest.approx(0.3) and var == pytest.approx(0.001)


def test_the_prior_fit_recovers_known_settings():
    rng = np.random.default_rng(0)
    n = rng.integers(5, 700, size=4000).astype(float)
    y = rng.normal(0.31, 0.03, size=4000) + rng.normal(0, np.sqrt(0.2 / n))
    fit = fit_normal_prior(y, n)
    assert fit["converged"]
    assert fit["mu"] == pytest.approx(0.31, abs=0.002)
    assert fit["tau2"] == pytest.approx(0.03 ** 2, rel=0.1)
    assert fit["sigma2"] == pytest.approx(0.2, rel=0.1)


@pytest.fixture
def seasons():
    return pd.DataFrame({"batter": [1, 1, 1, 2], "season": [2022, 2023, 2025, 2023],
                         "total": [40.0, 30.0, 10.0, 8.0], "n": [100.0, 100.0, 25.0, 20.0]})


def test_a_new_batter_starts_from_the_prior_and_a_returning_one_from_his_last_posterior(seasons):
    out, _ = season_chain(seasons, 0.3, 0.001, 0.2, delta2=0.0005)
    row = out.set_index(["batter", "season"])
    assert row.loc[(1, 2022), "m0"] == pytest.approx(0.3) and row.loc[(1, 2022), "v0"] == pytest.approx(0.001)
    assert row.loc[(2, 2023), "m0"] == pytest.approx(0.3)
    assert row.loc[(1, 2023), "m0"] == pytest.approx(row.loc[(1, 2022), "m_end"])
    assert row.loc[(1, 2023), "v0"] == pytest.approx(row.loc[(1, 2022), "v_end"] + 0.0005)


def test_a_missed_season_adds_two_seasons_of_drift(seasons):
    out, _ = season_chain(seasons, 0.3, 0.001, 0.2, delta2=0.0005)
    row = out.set_index(["batter", "season"])
    assert row.loc[(1, 2025), "v0"] == pytest.approx(row.loc[(1, 2023), "v_end"] + 2 * 0.0005)


def test_memory_one_ignores_seasons_before_the_last(seasons):
    out, _ = season_chain(seasons, 0.3, 0.001, 0.2, delta2=0.0005, memory="one")
    row = out.set_index(["batter", "season"])
    alone, alone_v = normal_posterior(0.3, 0.001, 30.0, 100.0, 0.2)
    assert row.loc[(1, 2025), "m0"] == pytest.approx(alone)
    assert row.loc[(1, 2025), "v0"] == pytest.approx(alone_v + 2 * 0.0005)


def test_a_first_season_after_the_data_begins_can_use_its_own_prior(seasons):
    out, _ = season_chain(seasons, 0.3, 0.001, 0.2, new_mu=0.28, new_tau2=0.0008, first_season=2022)
    row = out.set_index(["batter", "season"])
    assert row.loc[(1, 2022), "m0"] == pytest.approx(0.3)   # 2022 is when our data starts, so he isn't new
    assert row.loc[(2, 2023), "m0"] == pytest.approx(0.28) and row.loc[(2, 2023), "v0"] == pytest.approx(0.0008)


@pytest.fixture
def speed_boards():
    # Batter 1 is on the 2023 and 2025 boards; batter 2 only on 2025's; batter 3 on none.
    return pd.DataFrame({"batter": [1, 1, 2], "season": [2023, 2025, 2025], "speed": [27.0, 26.5, 29.0]})


def run_speed(rows, boards):
    pas = pd.DataFrame(rows, columns=["batter", "season", "game_date"])
    pas["first_date"] = pas.groupby(["batter", "season"])["game_date"].transform("min")
    return speed_as_of(pas, boards)


def test_speed_uses_the_most_recent_earlier_board_even_two_seasons_back(speed_boards):
    out = run_speed([(1, 2025, "2025-04-01"), (1, 2026, "2026-04-01"), (1, 2024, "2024-05-01")], speed_boards)
    assert out["speed"].tolist() == [27.0, 26.5, 27.0]   # never 2025's own value in 2025
    assert out["speed_source"].tolist() == ["prior_season"] * 3
    assert out["speed_board_season"].tolist() == [2023, 2025, 2023]


def test_with_no_earlier_board_speed_is_missing_on_the_first_date_then_this_seasons(speed_boards):
    out = run_speed([(2, 2025, "2025-06-01"), (2, 2025, "2025-06-01"), (2, 2025, "2025-06-02")], speed_boards)
    assert out["speed"].isna().tolist() == [True, True, False]
    assert out["speed"].iloc[2] == 29.0
    assert out["speed_source"].tolist() == ["first_date", "first_date", "current_season"]


def test_with_no_board_at_all_speed_stays_missing(speed_boards):
    out = run_speed([(3, 2025, "2025-04-01"), (3, 2025, "2025-04-02"), (2, 2024, "2024-07-01")], speed_boards)
    assert out["speed"].isna().all()
    assert out["speed_source"].tolist() == ["no_board"] * 3


@pytest.fixture
def two_seasons():
    # Batter 1: two regular PAs in 2025, one postseason PA, then 2026. Batter 2 bats only in the 2025 postseason.
    return pd.DataFrame({
        "group": ["regular", "regular", "postseason", "postseason", "regular", "postseason"],
        "season": [2025, 2025, 2025, 2025, 2026, 2025],
        "batter": [1, 1, 1, 1, 1, 2],
        "game_date": ["2025-05-01", "2025-05-02", "2025-10-01", "2025-10-02", "2026-04-01", "2025-10-01"],
        "xw_value": [0.5, 0.25, 2.0, 2.0, 0.0, 1.0],
        "xw_denom": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "one": 1.0})


def test_a_postseason_pa_sees_the_whole_regular_season_and_no_postseason(two_seasons):
    out = regular_season_as_of(two_seasons)
    assert out.loc[2, "asof_total"] == pytest.approx(0.75) and out.loc[2, "asof_n"] == 2
    assert out.loc[3, "asof_total"] == pytest.approx(0.75)   # not the 2.0 from the day before
    assert out.loc[2, "career_before"] == 2 and out.loc[3, "career_before"] == 2


def test_postseason_pas_never_count_toward_next_season_or_career(two_seasons):
    out = regular_season_as_of(two_seasons)
    assert out.loc[4, "asof_n"] == 0              # each season starts from zero
    assert out.loc[4, "career_before"] == 2       # two regular-season PAs, not four


def test_a_postseason_only_batter_has_nothing_counted(two_seasons):
    out = regular_season_as_of(two_seasons)
    assert out.loc[5, "asof_n"] == 0 and out.loc[5, "career_before"] == 0
    assert pd.isna(out.loc[5, "first_date"])
    assert out.loc[2, "first_date"] == "2025-05-01" and out.loc[4, "first_date"] == "2026-04-01"
